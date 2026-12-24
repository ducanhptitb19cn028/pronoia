"""OTLP/JSON (and Tempo's JSON) <-> domain telemetry.

Handles both wire variants seen in practice: OTLP/HTTP JSON (``resourceSpans``/``scopeSpans``,
hex ids, integer enums) and Tempo's query API (``batches``/``instrumentationLibrarySpans``,
base64 ids, enum names).
"""
from __future__ import annotations

import base64
import binascii
import re
from collections import defaultdict
from typing import Any, Iterable

from pronoia.domain.telemetry import MetricSample, Span, SpanKind, Trace

_KINDS = {0: SpanKind.UNSPECIFIED, 1: SpanKind.INTERNAL, 2: SpanKind.SERVER, 3: SpanKind.CLIENT,
          4: SpanKind.PRODUCER, 5: SpanKind.CONSUMER}
_HEX = re.compile(r"^[0-9a-fA-F]+$")


def _id(raw: str | None, hex_len: int) -> str | None:
    if not raw:
        return None
    if len(raw) == hex_len and _HEX.match(raw):
        return raw.lower()
    try:
        decoded = base64.b64decode(raw, validate=True).hex()
    except (binascii.Error, ValueError):
        return raw
    return None if set(decoded) == {"0"} else decoded


def any_value(v: dict) -> Any:
    if "stringValue" in v:
        return v["stringValue"]
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "arrayValue" in v:
        return [any_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return {kv["key"]: any_value(kv.get("value", {})) for kv in v["kvlistValue"].get("values", [])}
    return None


def attributes(items: Iterable[dict] | None) -> dict[str, Any]:
    return {a["key"]: any_value(a.get("value", {})) for a in items or []}


def _kind(raw: Any) -> SpanKind:
    if isinstance(raw, int):
        return _KINDS.get(raw, SpanKind.UNSPECIFIED)
    if isinstance(raw, str):
        name = raw.removeprefix("SPAN_KIND_").lower()
        return SpanKind(name) if name in SpanKind._value2member_map_ else SpanKind.UNSPECIFIED
    return SpanKind.UNSPECIFIED


def _is_error(status: dict | None) -> bool:
    code = (status or {}).get("code", 0)
    return code == 2 or code == "STATUS_CODE_ERROR"


def parse_otlp_traces(payload: dict) -> list[Span]:
    spans: list[Span] = []
    for rs in payload.get("resourceSpans") or payload.get("batches") or []:
        res = attributes(rs.get("resource", {}).get("attributes"))
        service = str(res.get("service.name", "unknown"))
        for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
            for s in ss.get("spans", []):
                spans.append(Span(
                    trace_id=_id(s.get("traceId"), 32) or "",
                    span_id=_id(s.get("spanId"), 16) or "",
                    parent_span_id=_id(s.get("parentSpanId"), 16),
                    service=service,
                    name=s.get("name", ""),
                    kind=_kind(s.get("kind", 0)),
                    start_ns=int(s.get("startTimeUnixNano", 0)),
                    end_ns=int(s.get("endTimeUnixNano", 0)),
                    status_error=_is_error(s.get("status")),
                    attributes=attributes(s.get("attributes")),
                ))
    return spans


def group_traces(spans: Iterable[Span]) -> list[Trace]:
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for s in spans:
        by_trace[s.trace_id].append(s)
    return [Trace(tid, tuple(sorted(ss, key=lambda s: s.start_ns))) for tid, ss in by_trace.items()]


def _point_value(p: dict) -> float | None:
    if "asDouble" in p:
        return float(p["asDouble"])
    if "asInt" in p:
        return float(p["asInt"])
    return None


def parse_otlp_metrics(payload: dict) -> list[MetricSample]:
    """Gauge and sum points as-is; histograms as ``<name>_count`` and ``<name>_sum``."""
    out: list[MetricSample] = []
    for rm in payload.get("resourceMetrics", []):
        res = {k: str(v) for k, v in attributes(rm.get("resource", {}).get("attributes")).items()}
        for sm in rm.get("scopeMetrics") or rm.get("instrumentationLibraryMetrics") or []:
            for m in sm.get("metrics", []):
                name = m.get("name", "")
                for p in m.get("gauge", {}).get("dataPoints", []):
                    value = _point_value(p)
                    if value is not None:
                        out.append(_sample(name, res, p, value, False))
                total = m.get("sum", {})
                counter = bool(total.get("isMonotonic")) and _cumulative(total)
                for p in total.get("dataPoints", []):
                    value = _point_value(p)
                    if value is not None:
                        out.append(_sample(name, res, p, value, counter))
                hist = m.get("histogram", {})
                for p in hist.get("dataPoints", []):
                    out.append(_sample(f"{name}_count", res, p, float(p.get("count", 0)), _cumulative(hist)))
                    if "sum" in p:
                        out.append(_sample(f"{name}_sum", res, p, float(p["sum"]), _cumulative(hist)))
    return out


def _cumulative(metric: dict) -> bool:
    """AGGREGATION_TEMPORALITY_CUMULATIVE is 2 (JSON may carry the enum name instead)."""
    t = metric.get("aggregationTemporality", 2)
    return t in (2, "2", "AGGREGATION_TEMPORALITY_CUMULATIVE")


def _sample(name: str, resource: dict, point: dict, value: float, monotonic: bool | None = None) -> MetricSample:
    labels = dict(resource)
    labels.update({k: str(v) for k, v in attributes(point.get("attributes")).items()})
    return MetricSample(name, labels, int(point.get("timeUnixNano", 0)) / 1e9, value, monotonic)


# -- writing (domain -> OTLP/JSON), for the demo, tests and recorded runs ----------------------
def _any(v: Any) -> dict:
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, (list, tuple)):
        return {"arrayValue": {"values": [_any(x) for x in v]}}
    return {"stringValue": str(v)}


def _kv(attrs: dict[str, Any]) -> list[dict]:
    return [{"key": k, "value": _any(v)} for k, v in attrs.items()]


_KIND_CODES = {kind: code for code, kind in _KINDS.items()}


def traces_to_otlp(traces: Iterable[Trace]) -> dict:
    """An OTLP/HTTP JSON export request, one resource per service."""
    by_service: dict[str, list[dict]] = defaultdict(list)
    for tr in traces:
        for s in tr.spans:
            span = {"traceId": s.trace_id, "spanId": s.span_id, "name": s.name,
                    "kind": _KIND_CODES.get(s.kind, 0),
                    "startTimeUnixNano": str(s.start_ns), "endTimeUnixNano": str(s.end_ns),
                    "attributes": _kv(dict(s.attributes)),
                    "status": {"code": 2} if s.status_error else {}}
            if s.parent_span_id:
                span["parentSpanId"] = s.parent_span_id
            by_service[s.service].append(span)
    return {"resourceSpans": [
        {"resource": {"attributes": _kv({"service.name": svc})},
         "scopeSpans": [{"scope": {"name": "pronoia"}, "spans": spans}]}
        for svc, spans in by_service.items()]}


def metrics_to_otlp(samples: Iterable[MetricSample]) -> dict:
    """Counters as monotonic cumulative sums, everything else as gauges (labels become point
    attributes)."""
    by_name: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for m in samples:
        by_name[(m.name, m.is_counter)].append({"timeUnixNano": str(int(round(m.t_s * 1e9))), "asDouble": m.value,
                                                "attributes": _kv(dict(m.labels))})

    def metric(name, counter, points):
        if counter:
            return {"name": name, "sum": {"dataPoints": points, "isMonotonic": True, "aggregationTemporality": 2}}
        return {"name": name, "gauge": {"dataPoints": points}}

    return {"resourceMetrics": [{"resource": {"attributes": []}, "scopeMetrics": [{
        "scope": {"name": "pronoia"},
        "metrics": [metric(n, c, pts) for (n, c), pts in by_name.items()]}]}]}
