"""Build an audit dataset: one row per request, with leakage-safe tiered features, the
replayed resilience state, and what the hindsight oracle needs.

Columns:
  ``T<k>:...``   telemetry features of tier k (visible at admission time)
  ``req:...``    attributes of the request itself (known at admission)
  ``res:<tier>:...``  breaker state replayed from the declared configuration over the outcomes
                 visible on <tier>; read only by the resilience-aware predictor
  ``pst:...``    the behaviour of visible requests of the same class in the window; read only
                 by the persistence predictor
  ``meta:...``   realised facts: never predictor input (masked at prediction time); the
                 resilience-aware latency predictor learns its path components from them
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

from pronoia.application.spec import AuditSpec
from pronoia.domain.behaviour import Behaviour, Mode
from pronoia.domain.scoring import quantile_levels
from pronoia.domain.ground_truth import Schedule
from pronoia.domain.noise import NoiseDeclaration
from pronoia.domain.oracle import mode_oracle
from pronoia.domain.resilience import CircuitBreaker
from pronoia.domain.telemetry import MetricSample, Span, Trace


@dataclass
class Row:
    run_id: str
    behaviour: Behaviour
    features: dict[str, float]
    ai_draws: tuple[float, ...] = ()              # realised draws of the declared noise
    noise: NoiseDeclaration | None = None
    mode_oracle: dict[str, float] | None = None   # keys: Mode values
    outcome_oracle: dict[str, float] | None = None  # keys: "True"/"False"
    replicate: str | None = None                  # probe group, when the spec declares one
    setting: tuple = ()                           # ground-truth settings at arrival (sorted items)


@dataclass
class Dataset:
    run_id: str
    rows: list[Row]
    volume_kb: dict[str, float] = field(default_factory=dict)   # cumulative, per request


def _attr_bytes(span: Span, names: Iterable[str] | None = None) -> int:
    items = span.attributes.items() if names is None else ((k, span.attributes[k]) for k in names if k in span.attributes)
    return sum(len(k) + len(str(v)) + 8 for k, v in items)


class _Replay:
    """Feeds visible guarded-call outcomes, in visibility order, through the compiled breaker."""

    def __init__(self, spec: AuditSpec, traces: list[Trace]):
        res = spec.resilience
        self.cb = CircuitBreaker(res.breaker)
        self.delay = spec.features.visibility_delay_s
        self.window = res.breaker.window_size
        self.timeout = res.timeout_s
        calls = [s for tr in traces for s in tr.spans if res.guarded_call.matches(s)]
        self.calls = sorted(calls, key=lambda s: s.end_ns)
        self.i = 0
        self.recent: list[Span] = []

    def advance(self, t_s: float) -> dict[str, float]:
        while self.i < len(self.calls) and self.calls[self.i].end_s + self.delay < t_s:
            s = self.calls[self.i]
            self.cb.try_acquire(s.start_s)          # the call happened, so it was permitted
            self.cb.record(not s.status_error, s.end_s)
            self.recent = (self.recent + [s])[-self.window:]
            self.i += 1
        if not self.recent:
            return {"permit": float(self.cb.would_permit(t_s)), "failure_rate": np.nan,
                    "timeout_risk": np.nan, "open_remaining_s": 0.0, "call_median_s": np.nan}
        failed = sum(s.status_error for s in self.recent)
        ok = [s.duration_s for s in self.recent if not s.status_error]
        slow = sum(d >= 0.95 * self.timeout for d in ok)
        return {"permit": float(self.cb.would_permit(t_s)),
                "failure_rate": failed / len(self.recent),
                "timeout_risk": slow / len(self.recent),
                "open_remaining_s": self.cb.open_remaining_s(t_s),
                "call_median_s": float(np.median(ok)) if ok else np.nan}


def _first(trace: Trace, selector) -> Span | None:
    return next((s for s in trace.spans if selector.matches(s)), None)


PST_LEVELS = quantile_levels(19)
MODES = tuple(m.value for m in Mode)


class _Context:
    """Telemetry indexed for windows: what was visible at any moment, and what it said."""

    def __init__(self, spec: AuditSpec, traces: list[Trace], metrics: list[MetricSample],
                 labels: Mapping[str, bool]):
        self.spec, self.fx = spec, spec.features
        self.behaviours: dict[str, Behaviour] = {}
        for tr in traces:
            b = spec.extractor.extract(tr)
            if tr.trace_id in labels:
                b = b.with_outcome(bool(labels[tr.trace_id]))
            self.behaviours[tr.trace_id] = b
        # Sorted indexes so each request only looks at its own window: O(n log n), not O(n^2).
        self.by_visibility = sorted(traces, key=lambda t: t.end_s)
        self.vis_times = [t.end_s + self.fx.visibility_delay_s for t in self.by_visibility]
        self.by_time = sorted(metrics, key=lambda m: m.t_s)
        self.m_times = [m.t_s for m in self.by_time]

    def features(self, t: float, request_class: str) -> dict[str, float]:
        fx = self.fx
        lo = t - fx.window_s
        window_traces = self.by_visibility[bisect_left(self.vis_times, lo): bisect_left(self.vis_times, t)]
        window_metrics = self.by_time[bisect_left(self.m_times, lo): bisect_left(self.m_times, t - fx.metric_delay_s)]
        feats = fx.features(t, metrics=window_metrics, traces=window_traces)
        feats[f"req:class={request_class}"] = 1.0
        same = [self.behaviours[tr.trace_id] for tr in window_traces
                if self.behaviours[tr.trace_id].request_class == request_class]
        feats["pst:n"] = float(len(same))
        if same:
            qs = np.quantile([b.latency_s for b in same], PST_LEVELS)
            for k, v in enumerate(qs, start=1):
                feats[f"pst:lat_q{k}"] = float(v)
            for m in MODES:
                feats[f"pst:mode={m}"] = float(np.mean([b.mode.value == m for b in same]))
        labelled = [b.outcome for b in same if b.outcome is not None]
        feats["pst:outcome_n"] = float(len(labelled))
        if labelled:
            feats["pst:outcome=True"] = float(np.mean(labelled))
            feats["pst:outcome=False"] = 1.0 - feats["pst:outcome=True"]
        return feats


def _call_facts(spec: AuditSpec, tr: Trace, b: Behaviour, feats: dict[str, float]) -> None:
    call = _first(tr, spec.resilience.guarded_call)
    feats["meta:entry"] = float(_first(tr, spec.resilience.entry) is not None)
    if call is None:
        feats["meta:call_s"], feats["meta:call_error"], feats["meta:rest_s"] = np.nan, np.nan, b.latency_s
    else:
        feats["meta:call_s"] = call.duration_s
        feats["meta:call_error"] = float(call.status_error)
        feats["meta:rest_s"] = b.latency_s - call.duration_s


def build_dataset(spec: AuditSpec, *, traces: list[Trace], metrics: list[MetricSample],
                  labels: Mapping[str, bool] | None = None, ground_truth: Schedule | None = None,
                  run_id: str = "run", only: set[str] | None = None) -> Dataset:
    """One row per request. ``only`` restricts the rows built, while all traces and metrics
    still serve as context (used by the live analyser for newly completed traces)."""
    labels = labels or {}
    gt = ground_truth or Schedule()
    traces = sorted(traces, key=lambda t: t.root().start_ns)
    ctx = _Context(spec, traces, metrics, labels)
    replay = _Replay(spec, traces) if spec.resilience else None
    replay_tier = spec.replay_tier()
    rows: list[Row] = []
    for tr in traces:
        if only is not None and tr.trace_id not in only:
            continue
        b = ctx.behaviours[tr.trace_id]
        feats = ctx.features(b.arrival_s, b.request_class)
        row = Row(run_id, b, feats, setting=tuple(sorted(gt.at(b.arrival_s).items())))
        if spec.replicate_attribute:
            value = tr.root().attributes.get(spec.replicate_attribute)
            row.replicate = None if value is None else str(value)
        if replay is not None and replay_tier is not None:
            for k, v in replay.advance(b.arrival_s).items():
                feats[f"res:{replay_tier}:{k}"] = v
            _call_facts(spec, tr, b, feats)
        _oracle(spec, tr, b, gt, row)
        rows.append(row)
    return Dataset(run_id, rows, _volume_kb(spec, traces, metrics, len(traces)))


def features_at(spec: AuditSpec, t_s: float, request_class: str, *, traces: list[Trace],
                metrics: list[MetricSample], labels: Mapping[str, bool] | None = None) -> dict[str, float]:
    """The features a request of ``request_class`` admitted at ``t_s`` would see (no ``meta:``)."""
    ctx = _Context(spec, traces, metrics, labels or {})
    feats = ctx.features(t_s, request_class)
    tier = spec.replay_tier()
    if spec.resilience is not None and tier is not None:
        replay = _Replay(spec, sorted(traces, key=lambda t: t.root().start_ns))
        for k, v in replay.advance(t_s).items():
            feats[f"res:{tier}:{k}"] = v
    return feats


def _oracle(spec: AuditSpec, tr: Trace, b: Behaviour, gt: Schedule, row: Row) -> None:
    if not spec.noise:
        return
    decl = spec.noise[0]
    ai = [s for s in tr.spans if decl.selector.matches(s)]
    ok = [s for s in ai if not s.status_error]
    setting = gt.at(ai[0].start_s if ai else b.arrival_s)
    extra = float(setting.get(decl.extra_latency_key, 0.0) or 0.0) if decl.extra_latency_key else 0.0
    error_rate = float(setting.get(decl.failure_rate_key, 0.0) or 0.0) if decl.failure_rate_key else 0.0
    tokens = [int(s.attributes.get(decl.output_tokens_attribute, decl.defaults.get("output_tokens", 0))) for s in ok]
    row.noise = decl
    row.ai_draws = tuple(s.duration_s - decl.latency.shift(n, extra) for s, n in zip(ok, tokens))

    observed = b.mode.value
    res = spec.resilience
    entry = _first(tr, res.entry) if res else None
    if res is None or entry is None:
        row.mode_oracle = {observed: 1.0}                 # nothing declared is random here
    else:
        call = _first(tr, res.guarded_call)
        upstream = (ai[0].start_s - call.start_s) if (ai and call) else 0.0
        n_tok = tokens[0] if tokens else int(decl.defaults.get("output_tokens", 0))
        dist = mode_oracle(decl.latency, permitted=call is not None, error_rate=error_rate,
                           timeout_s=res.timeout_s, upstream_s=upstream, output_tokens=n_tok,
                           extra_s=extra, failure_mode=res.failure_mode)
        dist = {m.value: p for m, p in dist.items()}
        row.mode_oracle = dist if observed in dist else {observed: 1.0}
    if spec.outcome_from_mode and b.outcome is not None:
        p_fail = 1.0 - row.mode_oracle.get(Mode.NORMAL.value, 0.0)
        row.outcome_oracle = {"False": p_fail, "True": 1.0 - p_fail}


def _volume_kb(spec: AuditSpec, traces: list[Trace], metrics: list[MetricSample], n: int) -> dict[str, float]:
    """Telemetry each tier adds per request, cumulative, from a simple byte model."""
    if n == 0:
        return {}
    out, running = {}, 0.0
    fx = spec.features
    for tier in fx.tiers:
        b = 0
        if tier.metrics:
            b += spec.metric_point_bytes * sum(1 for m in metrics if fx._owner(m) == tier.name)
        if tier.trace_hops:
            b += sum(spec.span_bytes_base + _attr_bytes(s) for tr in traces for s in tr.spans)
        if tier.span_attributes:
            b += sum(_attr_bytes(s, tier.span_attributes) for tr in traces for s in tr.spans)
        running += b / n / 1024.0
        out[tier.name] = running
    return out
