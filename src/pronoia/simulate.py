"""Synthetic telemetry with a known noise process, shaped like an AI path behind a breaker.

Requests reach an LLM through a gateway that guards the call with a count-based circuit
breaker. The LLM's latency is lognormal plus a per-token term, and it fails with an injected
error rate that follows a schedule. Because every random draw comes from a declared law, the
audit's floor is exact here. The tests, ``pronoia demo`` and anyone who wants to try Pronoia
without a running system use this module.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from pronoia.application.spec import AuditSpec, ResilienceSpec
from pronoia.domain.behaviour import BehaviourExtractor, ClassKey, default_mode_rules
from pronoia.domain.ground_truth import Schedule
from pronoia.domain.noise import LognormalLatency, NoiseDeclaration
from pronoia.domain.resilience import BreakerConfig, CircuitBreaker, FailureMode
from pronoia.domain.telemetry import MetricSample, Span, SpanKind, SpanSelector, Trace
from pronoia.domain.tiers import FeatureExtractor, MetricSelector, TierSpec

LATENCY = LognormalLatency(median_s=0.8, sigma=0.6, per_output_token_s=0.025)
OUTPUT_TOKENS = 64
AI_ROUTE, PLAIN_ROUTE = "/nl", "/orders"
PROBE_ATTRIBUTE = "pronoia.probe.group"
_ids = itertools.count(1)


def _span(trace_id, span_id, parent, service, name, kind, start_s, end_s, error=False, **attributes) -> Span:
    return Span(trace_id=trace_id, span_id=span_id or f"{next(_ids):016x}", parent_span_id=parent,
                service=service, name=name, kind=kind, start_ns=int(start_s * 1e9), end_ns=int(end_s * 1e9),
                status_error=error, attributes=dict(attributes))


def demo_spec(*, failure_mode: FailureMode = FailureMode.FAIL_OPEN, edge_metrics: bool = False,
              replicate_attribute: str | None = None) -> AuditSpec:
    """The declarations that match :func:`simulate_run`."""
    t0 = TierSpec("T0", metrics=(MetricSelector(name_regex=r"http\.server\.request\.duration_(count|sum)"),)
                  if edge_metrics else ())
    return AuditSpec(
        extractor=BehaviourExtractor(ClassKey(("http.route",)), default_mode_rules()),
        features=FeatureExtractor((t0, TierSpec("T2", trace_hops=True),
                                   TierSpec("T3", span_attributes=("resilience.degraded",))),
                                  window_s=30.0, visibility_delay_s=1.0),
        noise=(NoiseDeclaration(SpanSelector(service="mock-llm", kind=SpanKind.SERVER), LATENCY),),
        resilience=ResilienceSpec(
            entry=SpanSelector(service="llm-gateway", kind=SpanKind.SERVER),
            guarded_call=SpanSelector(service="llm-gateway", kind=SpanKind.CLIENT),
            breaker=BreakerConfig(window_size=20, minimum_calls=20, open_duration_s=10.0, half_open_calls=5),
            failure_mode=failure_mode, timeout_s=10.0),
        outcome_from_mode=True,
        replicate_attribute=replicate_attribute,
    )


@dataclass
class SyntheticRun:
    traces: list[Trace]
    labels: dict[str, bool]
    ground_truth: Schedule
    metrics: list[MetricSample] = field(default_factory=list)


def simulate_run(n: int = 600, *, seed: int = 3, interval_s: float = 0.5, start_s: float = 0.0,
                 error_window: tuple[float, float] = (200.0, 260.0), error_rate: float = 0.6,
                 extra_window: tuple[float, float] | None = None, extra_latency_s: float = 0.0,
                 failure_mode: FailureMode = FailureMode.FAIL_OPEN, plain_every: int = 0,
                 probe_every: int = 0, edge_metrics: bool = False, metric_interval_s: float = 5.0) -> SyntheticRun:
    """Open-loop requests every ``interval_s``.

    ``plain_every=k`` makes every k-th request a plain request with no AI call.
    ``probe_every=k`` marks every k-th AI request as an identical probe (replicate group "probe").
    Times in the windows are relative to ``start_s``.
    """
    rng = np.random.default_rng(seed)
    events = [(start_s, {"error_rate": 0.0, "extra_latency_s": 0.0}),
              (start_s + error_window[0], {"error_rate": error_rate}), (start_s + error_window[1], {"error_rate": 0.0})]
    if extra_window is not None:
        events += [(start_s + extra_window[0], {"extra_latency_s": extra_latency_s}),
                   (start_s + extra_window[1], {"extra_latency_s": 0.0})]
    gt = Schedule(sorted(events, key=lambda e: e[0]))
    cb = CircuitBreaker(demo_spec().resilience.breaker)
    traces, labels = [], {}
    for i in range(n):
        t0 = start_s + i * interval_s
        tid = f"{seed % 2**32:08x}{i:024x}"
        sid = lambda code: f"{seed % 2**16:04x}{i % 2**32:08x}{code:04x}"   # noqa: E731
        if plain_every and i % plain_every == plain_every - 1:
            work = 0.05 + rng.gamma(4.0, 0.02)
            child = _span(tid, sid(5), sid(1), "order-service", "POST /orders", SpanKind.SERVER,
                          t0 + 0.01, t0 + 0.01 + work)
            root = _span(tid, sid(1), None, "api-gateway", "POST orders", SpanKind.SERVER, t0, t0 + work + 0.02,
                         **{"http.route": PLAIN_ROUTE, "http.response.status_code": 200})
            traces.append(Trace(tid, (root, child)))
            continue
        setting = gt.at(t0)
        upstream = 0.3 + rng.uniform(0, 0.05)
        spans = []
        permitted = cb.try_acquire(t0 + upstream)
        failed_or_rejected = True
        ai = 0.0
        if permitted:
            failed = rng.uniform() < setting["error_rate"]
            ai = 0.01 if failed else (LATENCY.shift(OUTPUT_TOKENS, setting.get("extra_latency_s", 0.0))
                                      + rng.lognormal(LATENCY.mu, LATENCY.sigma))
            spans.append(_span(tid, sid(3), sid(2), "llm-gateway", "POST rag", SpanKind.CLIENT,
                               t0 + upstream, t0 + upstream + ai, error=failed))
            spans.append(_span(tid, sid(4), sid(3), "mock-llm", "POST /v1/completions", SpanKind.SERVER,
                               t0 + upstream, t0 + upstream + ai, error=failed,
                               **{"gen_ai.usage.output_tokens": OUTPUT_TOKENS}))
            cb.record(not failed, t0 + upstream + ai)
            failed_or_rejected = failed
        end = t0 + upstream + ai + 0.02
        fail_closed = failure_mode is FailureMode.FAIL_CLOSED and failed_or_rejected
        spans.append(_span(tid, sid(2), sid(1), "llm-gateway", "POST /v1/assist", SpanKind.SERVER,
                           t0 + 0.1, end - 0.01, error=fail_closed,
                           **{"resilience.degraded": failed_or_rejected and not fail_closed}))
        root_attrs = {"http.route": AI_ROUTE, "http.response.status_code": 503 if fail_closed else 200}
        if probe_every and i % probe_every == 0:
            root_attrs[PROBE_ATTRIBUTE] = "probe"
        spans.insert(0, _span(tid, sid(1), None, "api-gateway", "POST nl", SpanKind.SERVER, t0, end,
                              error=fail_closed, **root_attrs))
        traces.append(Trace(tid, tuple(spans)))
        labels[tid] = not failed_or_rejected
    metrics = _edge_metrics(traces, metric_interval_s) if edge_metrics else []
    return SyntheticRun(traces, labels, gt, metrics)


def _edge_metrics(traces: list[Trace], every_s: float) -> list[MetricSample]:
    """Cumulative request count and duration sum at the edge, sampled every ``every_s``."""
    ends = sorted((t.root().end_s, t.root().duration_s) for t in traces)
    out, count, total, j = [], 0, 0.0, 0
    t, stop = every_s * (int(ends[0][0] // every_s) + 1), ends[-1][0] + every_s
    labels = {"service.name": "api-gateway"}
    while t <= stop:
        while j < len(ends) and ends[j][0] <= t:
            count, total, j = count + 1, total + ends[j][1], j + 1
        out.append(MetricSample("http.server.request.duration_count", labels, t, float(count), True))
        out.append(MetricSample("http.server.request.duration_sum", labels, t, total, True))
        t += every_s
    return out
