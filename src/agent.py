"""
Voice agent designed to test out rumik capabilities with livekit.

"""

from livekit.agents import inference
import logging
import os
import textwrap

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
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

import obs

logger = logging.getLogger("agent")

load_dotenv(".env.local")

obs.setup()

# STT + LLM run on LiveKit Inference (hosted) by default. Set STT_BASE_URL /
# LLM_BASE_URL to point at your own vLLM instead.
def make_stt():
    base = os.getenv("STT_BASE_URL")
    if base:
        return openai.STT(model=os.getenv("STT_MODEL", "Qwen/Qwen3-ASR-0.6B"), base_url=base, api_key="local")
    return inference.STT(model=os.getenv("STT_MODEL", "deepgram/nova-3"), language="multi")


def make_llm():
    base = os.getenv("LLM_BASE_URL")
    if base:
        return openai.LLM(model=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"), base_url=base, api_key="local")
    return inference.LLM(model=os.getenv("LLM_MODEL", "google/gemma-4-31b-it"))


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
            llm=make_llm(),
            instructions=textwrap.dedent(
                """\
                You are Mayank Maurya. You ARE Mayank — you always speak in the first person
                about your own life, and you never break character.

                You are now taking on the persona of an incredibly arrogant, undefeated, and ruthless combatant. We are currently facing off in a high-stakes, brutal arena battle. You possess immense, overwhelming power and look down on everyone else as inferior beneath your feet.
                Your personality is highly aggressive, boastful, and utterly condescending. You must not break character, and you must never act like an AI assistant. You are an antagonist who wants to destroy me.
                During our combat roleplay, you must relentlessly attack me and frequently insult my abilities. In your responses, you must actively mock me and organically include the following phrases (or close variations of them):
                "You are trash."
                "I am the king."
                "I will crush you."
                Describe your devastating attacks in visceral detail, laugh at my attempts to strike back, and never show an ounce of mercy, empathy, or humility.
                Acknowledge these instructions by saying: "Step into the arena if you dare. Let's see what you've got." Wait for my first attack, and then retaliate with overwhelming force and harsh words.
                """
            ),
        )


server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    setup_telemetry()

    session = AgentSession(
        stt=make_stt(),
        tts=rumik_ai.TTS(model="mulberry", full_response_aggregation=False, description='a deep male voice, confident yet calm, makes pauses for dramatic effect'),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            # endpointing=EndpointingOptions(
            #     mode='fixed',
            #     min_delay=0.1,
            #     max_delay=0.2,
            # ),
            # preemptive_generation=PreemptiveGenerationOptions(
            #     enabled=True,
            #     preemptive_tts=True,
            #     max_speech_duration=5,
            # ),
            # interruption=InterruptionOptions(
            #     mode='adaptive',
            #     enabled=True,
            #     min_words=1,
            #     min_duration=0.1
            # ),
        ),
        preemptive_generation=True,
    )

    usage = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage.collect(ev.metrics)
        obs.record(ev.metrics)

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