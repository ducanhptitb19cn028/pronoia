"""Shared test builders. Times are seconds in tests; the domain stores nanoseconds."""
from __future__ import annotations

import itertools

import pytest

from pronoia.domain.telemetry import Span, SpanKind, Trace

_ids = itertools.count(1)


def make_span(trace_id="t1", span_id=None, parent=None, service="svc", name="op",
              kind=SpanKind.SERVER, start_s=0.0, end_s=1.0, error=False, **attributes) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id or f"s{next(_ids)}",
        parent_span_id=parent,
        service=service,
        name=name,
        kind=kind,
        start_ns=int(start_s * 1e9),
        end_ns=int(end_s * 1e9),
        status_error=error,
        attributes={k.replace("__", "."): v for k, v in attributes.items()},
    )


def nl_lookup_trace(trace_id="t1", start_s=0.0, ai_s=2.0, upstream_s=0.3, status=200,
                    degraded=False, guarded_call=True, tokens=64) -> Trace:
    """A Class A' trace: gateway -> order -> llm-gateway -> rag -> mock-llm."""
    total = upstream_s + (ai_s if guarded_call else 0.0) + 0.05
    root = make_span(trace_id, "root", None, "api-gateway", "POST /api/orders/nl-lookup",
                     SpanKind.SERVER, start_s, start_s + total,
                     http__request__method="POST", http__route="/api/orders/nl-lookup",
                     http__response__status_code=status)
    gw = make_span(trace_id, "gw", "root", "llm-gateway", "POST /v1/assist", SpanKind.SERVER,
                   start_s + 0.1, start_s + total - 0.02, **{"resilience.degraded": degraded})
    spans = [root, gw]
    if guarded_call:
        call = make_span(trace_id, "call", "gw", "llm-gateway", "POST rag", SpanKind.CLIENT,
                         start_s + upstream_s - 0.05, start_s + upstream_s + ai_s)
        llm = make_span(trace_id, "llm", "call", "mock-llm", "POST /v1/completions",
                        SpanKind.SERVER, start_s + upstream_s, start_s + upstream_s + ai_s,
                        **{"gen_ai.usage.output_tokens": tokens})
        spans += [call, llm]
    return Trace(trace_id, tuple(spans))


@pytest.fixture
def span():
    return make_span
