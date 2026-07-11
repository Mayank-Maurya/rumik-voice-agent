"""Push per-turn voice metrics to an OTel collector (set OTEL_EXPORTER_OTLP_ENDPOINT)."""

import os

from livekit.agents import metrics as lk

_h: dict = {}
_turns = None


def setup() -> None:
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return  # monitoring off unless an endpoint is configured

    from opentelemetry import metrics as om
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    reader = PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=5000)
    om.set_meter_provider(MeterProvider(metric_readers=[reader]))
    meter = om.get_meter("voice-agent")

    global _turns
    _h["stt"] = meter.create_histogram("voice.stt.duration", unit="s")
    _h["llm"] = meter.create_histogram("voice.llm.ttft", unit="s")
    _h["tts"] = meter.create_histogram("voice.tts.ttfb", unit="s")
    _h["eou"] = meter.create_histogram("voice.eou.delay", unit="s")
    _turns = meter.create_counter("voice.turns")


def record(ev) -> None:
    if not _h:
        return
    if isinstance(ev, lk.STTMetrics) and ev.duration:
        _h["stt"].record(ev.duration)
    elif isinstance(ev, lk.LLMMetrics) and ev.ttft:
        _h["llm"].record(ev.ttft)
    elif isinstance(ev, lk.TTSMetrics) and ev.ttfb:
        _h["tts"].record(ev.ttfb)
    elif isinstance(ev, lk.EOUMetrics):
        _h["eou"].record(ev.end_of_utterance_delay)
        _turns.add(1)
