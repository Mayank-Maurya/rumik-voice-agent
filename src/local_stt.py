"""
Streaming LiveKit STT plugin for the VoiceAI processing-engine STT service.

The service (VoiceAI-Backend/processing-engine/stt_service.py) is a streaming
WebSocket STT that runs its own turn detection:

    ws://<host>:7003/ws/stt
      client -> server (binary): PCM16 mono @ 16 kHz, streamed continuously
      client -> server (text)  : {"speech": true} | {"silence": true}
      server -> client (text)  : {"text": str, "is_final": bool,
                                  "emotion"?: str, "emotion_score"?: float}

It transcribes *while you speak* (partials every ~0.7 s) and only commits a
final once it's told silence started AND its own smart-turn model agrees — so it
needs a VAD to feed it the speech/silence signals.

This is a true streaming STT (streaming=True): it holds one WebSocket per
session, streams audio continuously, runs a local silero VAD to drive the
speech/silence signals, and emits INTERIM_TRANSCRIPT (partials) /
FINAL_TRANSCRIPT (finals, emotion in metadata). It also emits START/END_OF_SPEECH
off the backend's own decision, so pair it with `turn_detection="stt"` in the
AgentSession: the backend then owns end-of-turn and no extra LiveKit EOU model
sits in the path.

Note: the backend ignores audio shorter than its MIN_AUDIO_SEC (0.3 s) and won't
emit a final for it — which is the desired behavior (don't answer a 0.2 s blip).
"""

from __future__ import annotations

import asyncio
import json

import aiohttp
from livekit.agents import (
    APIConnectionError,
    stt,
    utils,
)
from livekit.agents import vad as vad_lib
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

TARGET_SAMPLE_RATE = 16000  # the service assumes 16 kHz PCM16 mono


class ProcessingEngineSTT(stt.STT):
    def __init__(
        self,
        *,
        ws_url: str,
        vad: vad_lib.VAD,
        language: str = "en",
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=True, interim_results=True)
        )
        self._ws_url = ws_url
        self._vad = vad
        self._language = language

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechStream:
        return _ProcessingEngineStream(
            stt=self,
            ws_url=self._ws_url,
            vad=self._vad,
            language=language if is_given(language) else self._language,
            conn_options=conn_options,
        )

    async def _recognize_impl(
        self,
        buffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        # Streaming-only plugin; the AgentSession drives it through stream().
        raise NotImplementedError("ProcessingEngineSTT is streaming-only; use stream()")


class _ProcessingEngineStream(stt.SpeechStream):
    def __init__(self, *, stt, ws_url, vad, language, conn_options) -> None:
        # sample_rate=16k => the base resamples pushed frames to 16 kHz for us.
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=TARGET_SAMPLE_RATE)
        self._ws_url = ws_url
        self._vad = vad
        self._language = language

    async def _run(self) -> None:
        ws = await utils.http_context.http_session().ws_connect(self._ws_url)
        vad_stream = self._vad.stream()

        async def _forward_audio() -> None:
            # Stream resampled 16 kHz frames to the backend, and mirror them into
            # the VAD so it can tell us when speech starts/stops.
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    continue
                vad_stream.push_frame(data)
                if not ws.closed:
                    await ws.send_bytes(bytes(data.data))
            vad_stream.end_input()
            if not ws.closed:  # session ended -> close socket so _recv unblocks
                await ws.close()

        async def _vad_signals() -> None:
            # Turn the VAD's speech/silence transitions into the control messages
            # the backend needs to run its own endpointing.
            async for ev in vad_stream:
                if ws.closed:
                    break
                if ev.type == vad_lib.VADEventType.START_OF_SPEECH:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                    )
                    await ws.send_str(json.dumps({"speech": True}))
                elif ev.type == vad_lib.VADEventType.END_OF_SPEECH:
                    await ws.send_str(json.dumps({"silence": True}))

        async def _recv() -> None:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    self._handle_message(json.loads(msg.data))
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.ERROR,
                ):
                    break

        tasks = [
            asyncio.create_task(_forward_audio()),
            asyncio.create_task(_vad_signals()),
            asyncio.create_task(_recv()),
        ]
        try:
            await asyncio.gather(*tasks)
        except Exception as e:  # WS dropped mid-session -> let the base retry/reconnect
            raise APIConnectionError() from e
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await vad_stream.aclose()
            if not ws.closed:
                await ws.close()

    def _handle_message(self, data: dict) -> None:
        text = (data.get("text") or "").strip()
        if not text:
            return

        if data.get("is_final"):
            metadata = None
            if data.get("emotion") is not None:
                metadata = {
                    "emotion": data.get("emotion"),
                    "emotion_score": data.get("emotion_score"),
                }
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[
                        stt.SpeechData(text=text, language=self._language, metadata=metadata)
                    ],
                )
            )
            # Backend committed the turn -> signal end-of-turn (turn_detection="stt").
            self._event_ch.send_nowait(
                stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH)
            )
        else:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[stt.SpeechData(text=text, language=self._language)],
                )
            )
