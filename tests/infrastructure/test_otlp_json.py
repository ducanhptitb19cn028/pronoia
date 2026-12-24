import base64

from pronoia.domain.telemetry import SpanKind
from pronoia.infrastructure.otlp_json import group_traces, parse_otlp_metrics, parse_otlp_traces

TRACE_HEX = "5b8efff798038103d269b633813fc60c"
SPAN_HEX = "eee19b7ec3c1b174"


def otlp_payload():
    return {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "api-gateway"}}]},
        "scopeSpans": [{"spans": [{
            "traceId": TRACE_HEX, "spanId": SPAN_HEX, "parentSpanId": "",
            "name": "POST /api/orders", "kind": 2,
            "startTimeUnixNano": "1000000000", "endTimeUnixNano": "1500000000",
            "attributes": [
                {"key": "http.response.status_code", "value": {"intValue": "503"}},
                {"key": "resilience.degraded", "value": {"boolValue": True}},
                {"key": "ratio", "value": {"doubleValue": 0.5}},
            ],
            "status": {"code": 2},
        }]}],
    }]}


def test_parses_otlp_json_spans():
    [s] = parse_otlp_traces(otlp_payload())
    assert (s.trace_id, s.span_id, s.parent_span_id) == (TRACE_HEX, SPAN_HEX, None)
    assert s.service == "api-gateway" and s.kind is SpanKind.SERVER
    assert s.duration_s == 0.5 and s.status_error
    assert s.attributes == {"http.response.status_code": 503, "resilience.degraded": True, "ratio": 0.5}


def test_parses_tempo_batches_with_base64_ids_and_enum_names():
    b64 = lambda h: base64.b64encode(bytes.fromhex(h)).decode()
    payload = {"batches": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "mock-llm"}}]},
        "instrumentationLibrarySpans": [{"spans": [{
            "traceId": b64(TRACE_HEX), "spanId": b64(SPAN_HEX), "parentSpanId": b64("00000000000000aa"),
            "name": "POST /v1/completions", "kind": "SPAN_KIND_CLIENT",
            "startTimeUnixNano": "0", "endTimeUnixNano": "2000000000",
            "status": {"code": "STATUS_CODE_OK"},
        }]}],
    }]}
    [s] = parse_otlp_traces(payload)
    assert s.trace_id == TRACE_HEX and s.parent_span_id == "00000000000000aa"
    assert s.kind is SpanKind.CLIENT and not s.status_error


def test_groups_spans_into_traces():
    spans = parse_otlp_traces(otlp_payload()) * 1
    [t] = group_traces(spans)
    assert t.trace_id == TRACE_HEX and len(t.spans) == 1


def test_parses_gauge_sum_and_histogram_points():
    payload = {"resourceMetrics": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "llm-gateway"}}]},
        "scopeMetrics": [{"metrics": [
            {"name": "breaker_state", "gauge": {"dataPoints": [
                {"timeUnixNano": "3000000000", "asInt": "1",
                 "attributes": [{"key": "name", "value": {"stringValue": "rag"}}]}]}},
            {"name": "requests", "sum": {"dataPoints": [{"timeUnixNano": "3000000000", "asDouble": 7.0}]}},
            {"name": "latency", "histogram": {"dataPoints": [
                {"timeUnixNano": "3000000000", "count": "4", "sum": 2.0}]}},
        ]}],
    }]}
    got = {(m.name, m.labels.get("name")): m for m in parse_otlp_metrics(payload)}
    assert got[("breaker_state", "rag")].value == 1.0
    assert got[("breaker_state", "rag")].labels["service.name"] == "llm-gateway"
    assert got[("requests", None)].value == 7.0 and got[("requests", None)].t_s == 3.0
    assert got[("latency_count", None)].value == 4.0 and got[("latency_sum", None)].value == 2.0


def test_traces_round_trip_through_otlp_json():
    from pronoia.infrastructure.otlp_json import traces_to_otlp
    from pronoia.simulate import simulate_run
    run = simulate_run(20, plain_every=4)
    back = {t.trace_id: t for t in group_traces(parse_otlp_traces(traces_to_otlp(run.traces)))}
    assert set(back) == {t.trace_id for t in run.traces}
    for t in run.traces:
        assert sorted(back[t.trace_id].spans, key=lambda s: s.span_id) == sorted(t.spans, key=lambda s: s.span_id)


def test_simulated_ids_are_valid_otlp_hex():
    from pronoia.simulate import simulate_run
    t = simulate_run(3).traces[1]
    assert len(t.trace_id) == 32 and int(t.trace_id, 16) >= 0
    assert all(len(s.span_id) == 16 and int(s.span_id, 16) >= 0 for s in t.spans)


def test_metrics_round_trip_through_otlp_json():
    from pronoia.infrastructure.otlp_json import metrics_to_otlp
    from pronoia.simulate import simulate_run
    samples = simulate_run(40, edge_metrics=True).metrics
    back = parse_otlp_metrics(metrics_to_otlp(samples))
    key = lambda m: (m.name, m.t_s)
    assert sorted(back, key=key) == sorted(samples, key=key)


def test_monotonic_sums_and_histograms_are_counters_and_gauges_are_not():
    point = {"timeUnixNano": "1000000000", "asDouble": 3.0, "attributes": []}
    doc = {"resourceMetrics": [{"resource": {"attributes": []}, "scopeMetrics": [{"metrics": [
        {"name": "c_total", "sum": {"isMonotonic": True, "aggregationTemporality": 2, "dataPoints": [point]}},
        {"name": "g", "gauge": {"dataPoints": [point]}},
        {"name": "h", "histogram": {"aggregationTemporality": 2, "dataPoints": [
            {"timeUnixNano": "1000000000", "count": "4", "sum": 2.0}]}}]}]}]}
    kinds = {m.name: m.monotonic for m in parse_otlp_metrics(doc)}
    assert kinds == {"c_total": True, "g": False, "h_count": True, "h_sum": True}
