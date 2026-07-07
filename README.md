# rumik-voice-agent

A LiveKit Agents voice pipeline, instrumented from day one, meant to replace
hand-editing the old personal pipeline. Turn detection, interruption, and
telemetry are the framework's job. Your job starts at understanding what it's
doing, then customizing the TTS stage with your own work.

## Setup

1. Create a free LiveKit Cloud project at https://cloud.livekit.io
2. Copy `.env.example` to `.env.local` and fill in the three LiveKit values
   from your project settings.
3. Install dependencies (uv is what the LiveKit examples use, pip works too):
   ```
   uv sync
   # or: pip install -e .
   ```
4. Run it in console mode — talks to you directly in the terminal, no
   frontend needed for now:
   ```
   uv run src/agent.py console
   # or: python src/agent.py console
   ```

You should hear the agent greet you and see per-turn latency numbers printed
to the console (that's the `metrics_collected` handler in `agent.py` already
wired up).

## What to actually do with this, in order

1. **Talk to it. Read the console metrics.** Before changing anything, get a
   feel for what LLM TTFT, TTS TTFB, and end-of-turn delay actually look like
   with zero customization. This is your new latency baseline — replaces
   the old pipeline's Week 1 instrumentation work, already done for you.
2. **Interrupt it on purpose.** Mid-word, during a pause, back to back. Watch
   how the built-in turn detector and interruption handling behave. Note
   where it gets it wrong before you touch the `TurnHandlingOptions` knobs in
   `agent.py`.
3. **Point telemetry at a real backend.** Console output is fine for day one;
   swap the exporter in `setup_telemetry()` for an OTLP endpoint (Jaeger,
   SigNoz, Langfuse all work) once you want a dashboard instead of scrollback.
4. **Swap the TTS stage.** This is the one piece worth building from scratch,
   because it's where your own XTTS/SNAC work actually lives. LiveKit Agents
   lets you implement a custom TTS plugin instead of using `inference.TTS` —
   that's the point where this project stops being a framework demo and
   starts being yours.

## A latency reality check

Published production medians across real voice-agent traffic sit around
1.4-1.7s end to end, p99 in the 3-5s range. Sub-500ms is real but only shows
up with streaming at every stage, warmed-up model contexts, and the kind of
instrumentation this project already has wired in — not by default. Don't
benchmark yourself against the marketing numbers on day one.
