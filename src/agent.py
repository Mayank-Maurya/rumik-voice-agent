"""
Voice agent designed to test out rumik capabilities with livekit.

"""

from livekit.agents import InterruptionOptions
from livekit.agents import UserTurnLimitOptions
from livekit.agents import PreemptiveGenerationOptions
from livekit.agents import EndpointingOptions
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
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# The heavy services (vLLM + STT) run on your GPU box, reachable over the LAN.
_HOST = os.getenv("PROCESSING_ENGINE_HOST", "192.168.1.4")
LLM_BASE_URL = os.getenv("VLLM_BASE_URL", f"http://{_HOST}:8001/v1")
LLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
STT_BASE_URL = os.getenv("STT_BASE_URL", f"http://{_HOST}:8002/v1")
STT_MODEL = os.getenv("STT_MODEL", "Qwen/Qwen3-ASR-0.6B")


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
    proc.userdata["vad"] = silero.VAD.load(min_silence_duration=0.2)


server.setup_fnc = prewarm


@server.rtc_session(agent_name="voice-agent")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    setup_telemetry()

    session = AgentSession(
        stt=openai.STT(model=STT_MODEL, base_url=STT_BASE_URL, api_key="local"),
        tts=rumik_ai.TTS(model="muga", tone="happy", full_response_aggregation=False),
        vad=ctx.proc.userdata["vad"],
        turn_handling=TurnHandlingOptions(
            turn_detection=MultilingualModel(
                unlikely_threshold=0.2,
            ),
            endpointing=EndpointingOptions(
                mode='fixed',
                min_delay=0.3,
                max_delay=0.4,
            ),
            preemptive_generation=PreemptiveGenerationOptions(
                enabled=True,
                preemptive_tts=True,
                max_speech_duration=5,
            ),
            interruption=InterruptionOptions(
                mode='adaptive',
                enabled=True,
                min_words=1,
                min_duration=0.2
            ),
        ),
        preemptive_generation=True,
    )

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