"""
Voice agent designed to test out rumik capabilities with livekit.

"""

import logging
import os
import textwrap

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    TurnHandlingOptions,
    cli,
    metrics,
    room_io,
)
from livekit.agents.voice import MetricsCollectedEvent
from livekit.agents.telemetry import set_tracer_provider
from livekit.plugins import ai_coustics
from livekit.plugins import openai
from livekit.plugins import rumik_ai
from livekit.plugins import silero

from local_stt import ProcessingEngineSTT

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# The heavy services (vLLM + STT) run on your GPU box, reachable over the LAN.
_HOST = os.getenv("PROCESSING_ENGINE_HOST", "192.168.1.4")
LLM_BASE_URL = os.getenv("VLLM_BASE_URL", f"http://{_HOST}:8001/v1")
LLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
STT_WS_URL = os.getenv("STT_WS_URL", f"ws://{_HOST}:7003/ws/stt")


# Telemetry: LiveKit Agents emits OpenTelemetry spans and metrics
def setup_telemetry():
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
    )

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    # --- swap the block above for this once you have a real backend ---
    # from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    # provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
    #     endpoint="http://localhost:4318/v1/traces",  # or your backend's OTLP endpoint
    # )))

    trace.set_tracer_provider(provider)
    set_tracer_provider(provider)


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            llm=openai.LLM(
                model=LLM_MODEL,
                base_url=LLM_BASE_URL,
                api_key="not-needed",
            ),
            instructions=textwrap.dedent(
                """\
                You are a voice assistant used for testing a voice AI pipeline.

                - Respond in plain text only. Never use markdown, lists, or emojis.
                - Keep replies brief: one to three sentences.
                - If asked what you are, say you're a test agent for pipeline development.
                """
            ),
        )


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    # Load silero VAD once per worker process, before the first turn
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="voice-agent")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    setup_telemetry()

    session = AgentSession(

        # Streaming STT over the processing-engine WebSocket; it runs its own
        # silero VAD internally to drive the backend's speech/silence signals.
        stt=ProcessingEngineSTT(ws_url=STT_WS_URL, vad=ctx.proc.userdata["vad"]),

        # full_response_aggregation=False -> muga synthesizes sentence-by-sentence
        # instead of waiting for the whole LLM reply (lower TTS time-to-first-byte).
        tts=rumik_ai.TTS(model="muga", tone="neutral", full_response_aggregation=False),

        vad=ctx.proc.userdata["vad"],
        
        turn_handling=TurnHandlingOptions(
            # STT-driven: the backend's smart-turn owns end-of-turn (our STT
            # emits END_OF_SPEECH when it commits), so no separate EOU model.
            turn_detection="stt",
            # allow_interruptions=True is the default.
            # min_interruption_duration=0.5,   # min seconds of speech to count as a real interrupt
            # min_interruption_words=0,        # min words (once STT confirms them) to count as real
            # false_interruption_timeout=1.0,  # how long to pause before deciding an interrupt was real
            # resume_false_interruption=True,  # resume the paused response if it wasn't real
            # min_endpointing_delay=0.5,       # min silence before considering the user's turn done
        ),
        preemptive_generation=True,
    )

    # Read what the framework already gives you before writing anything new.
    # This prints per-stage latency for every turn; the spans from
    # setup_telemetry() above carry the same data to whatever backend you
    # point them at.
    usage = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage.collect(ev.metrics)

    async def log_usage():
        logger.info(f"Session usage summary: {usage.get_summary()}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)