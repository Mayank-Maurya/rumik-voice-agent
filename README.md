# voice-agent-scaffold

A LiveKit Agents voice pipeline, instrumented from the start. Turn
detection, interruption handling, and telemetry are the framework's job —
this scaffold is set up so you're reading and tuning that machinery, not
rebuilding it, and can focus your own work on the parts that actually
differentiate a pipeline: the TTS/voice layer, and how deliberately
everything else is configured.

## Setup

1. Create a free LiveKit Cloud project at https://cloud.livekit.io
2. Copy `.env.example` to `.env.local` and fill in the three LiveKit values
   from your project settings.
3. Install dependencies with uv:
   ```
   uv sync
   ```
4. Run it in console mode — talks to you directly in the terminal, no
   frontend needed:
   ```
   uv run src/agent.py console
   ```

Use `uv` for both installing and running. Mixing in a plain `pip install`
against a different environment is the most common way this breaks —
`uv run` manages its own environment based on `pyproject.toml` and
re-syncs against it before every run, so anything installed outside that
loop won't reliably be there.

You should hear the agent greet you and see per-turn latency numbers
printed to the console — that's the `metrics_collected` handler in
`agent.py`, already wired up.

## What to actually do with this, in order

1. **Talk to it. Read the console metrics.** Before changing anything, get
   a feel for what LLM TTFT, TTS TTFB, and end-of-turn delay look like with
   zero customization. This is your baseline.
2. **Interrupt it on purpose.** Mid-word, during a pause, back to back.
   Watch how the built-in turn detector and interruption handling behave
   before you touch the `TurnHandlingOptions` knobs in `agent.py`.
3. **Point telemetry at a real backend.** Console output is fine for day
   one; swap the exporter in `setup_telemetry()` for an OTLP endpoint
   (Jaeger, SigNoz, and Langfuse all work) once you want a dashboard
   instead of scrollback.
4. **Add a custom or third-party TTS plugin.** This is the piece worth
   building or integrating deliberately, since it's where your own work
   actually lives. `pyproject.toml` has a commented example showing how to
   pull in a plugin that isn't published on PyPI via a git dependency.

## A latency reality check

Published production medians across real voice-agent traffic sit around
1.4-1.7s end to end, p99 in the 3-5s range. Sub-500ms is real but only
shows up with streaming at every stage, warmed-up model contexts, and the
kind of instrumentation this project already has wired in — not by
default. Calibrate expectations accordingly.