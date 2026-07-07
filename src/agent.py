"""
Voice agent scaffold — LiveKit Agents, built on the official starter template.

This is deliberately NOT built from raw sockets. Turn detection, interruption
handling, and telemetry plumbing are solved problems in this framework — the
value is in understanding and tuning them, not reimplementing them. The parts
worth going deep on from scratch are marked with # >>> below.
"""

import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
    metrics,
    room_io,
)
from livekit.agents.voice import MetricsCollectedEvent
from livekit.agents.telemetry import set_tracer_provider
from livekit.plugins import ai_coustics

logger = logging.getLogger("agent")

load_dotenv(".env.local")


# >>> INSTRUMENTATION — this is the "Week 1" work from the roadmap.
# LiveKit Agents has OpenTelemetry support built in: every STT/LLM/TTS/VAD
# call already emits spans and metrics (LLMMetrics: TTFT, tokens/sec;
# STTMetrics: audio duration vs. request duration; TTSMetrics: TTFB,
# character count; VADMetrics: idle vs. inference time; EOUMetrics:
# end-of-turn delay). Your job isn't to build spans from scratch — it's to
# point them somewhere and read them. Console exporter below requires zero
# external services, so you can see real numbers on your first run. Swap in
# the OTLP exporter (commented) once you want a real dashboard — Jaeger,
# SigNoz, Honeycomb, Langfuse all speak OTLP.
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
            # >>> LLM — the reasoning stage. First-token latency matters more
            # here than raw quality for voice; a model with sub-300ms TTFT
            # beats a "smarter" one with a 1s first token, since that 1s eats
            # most of your voice latency budget on its own.
            llm=inference.LLM(model="google/gemma-4-31b-it"),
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


@server.rtc_session(agent_name="rumik-track-agent")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    setup_telemetry()

    session = AgentSession(
        # >>> STT — your agent's ears. "multi" language here matches your
        # Hinglish/code-switching interest later; worth testing explicitly
        # once you're past the plumbing stage.
        stt=inference.STT(model="deepgram/nova-3", language="multi"),
        # >>> TTS — THIS IS THE SWAP POINT for your own work later. Right now
        # it's a hosted Cartesia voice so the pipeline runs end to end on day
        # one. When you're ready, replace this with a custom TTS plugin
        # wrapping your XTTS setup — LiveKit Agents lets you implement the
        # TTS interface directly (see docs.livekit.io/agents/models/tts and
        # "custom plugins") rather than being locked to hosted providers.
        tts=inference.TTS(
            model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
        ),
        # >>> TURN DETECTION / BARGE-IN — this is your "Week 3-4" work,
        # reframed. The transformer-based TurnDetector below already combines
        # semantic understanding with acoustic cues (pitch, rhythm) to decide
        # when someone's actually done talking — the same problem your
        # roadmap had you hand-building an endpointing heuristic for. Read
        # what it does, watch it get barge-in right and wrong in practice,
        # THEN tune the parameters below deliberately instead of accepting
        # the defaults blind. That's the "from scratch" understanding that
        # actually matters here.
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            # allow_interruptions=True is the default. Real, verified knobs
            # (checked against the actual TurnHandlingOptions source, not
            # docs) — this is your barge-in sensitivity dial:
            # min_interruption_duration=0.5,     # min seconds of speech to count as a real interrupt
            # min_interruption_words=0,          # min words (once STT confirms them) to count as real
            # false_interruption_timeout=1.0,    # how long to pause before deciding an interrupt was real
            # resume_false_interruption=True,    # resume the paused response if it wasn't real
            # min_endpointing_delay=0.5,         # min silence before considering the user's turn done
        ),
        preemptive_generation=True,
    )

    # >>> METRICS — read what the framework already gives you before writing
    # anything new. This prints per-stage latency for every turn to your
    # console; the spans from setup_telemetry() above carry the same data
    # to whatever backend you point them at.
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
