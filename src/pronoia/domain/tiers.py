"""Telemetry tiers and leakage-safe feature extraction.

A predictor for a request admitted at time t may use only telemetry an operator would have
had at t. Metric samples are visible at their timestamp. A trace becomes visible only once
its last span has ended and the exporter has flushed it (``visibility_delay_s``, 5 s for the
default OpenTelemetry batch span processor). Spans of requests still in flight are never
visible, so concurrency must come from metrics, not from traces.

Tiers are cumulative: a model on tier k uses the columns of tiers 0..k plus the request's own
attributes (``req:`` columns). A metric series belongs to the first tier that selects it.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from pronoia.domain.telemetry import MetricSample, Trace, series_key

REQUEST_PREFIX = "req:"


@dataclass(frozen=True)
class MetricSelector:
    name: str | None = None                  # exact metric name; None matches any
    labels: Mapping[str, str] = field(default_factory=dict)
    name_regex: str | None = None

    def matches(self, s: MetricSample) -> bool:
        if self.name is not None and s.name != self.name:
            return False
        if self.name_regex is not None and not re.fullmatch(self.name_regex, s.name):
            return False
        return all(s.labels.get(k) == v for k, v in self.labels.items())


@dataclass(frozen=True)
class TierSpec:
    name: str
    metrics: tuple[MetricSelector, ...] = ()
    trace_hops: bool = False
    span_attributes: tuple[str, ...] = ()


class FeatureExtractor:
    def __init__(self, tiers: Sequence[TierSpec], *, window_s: float, visibility_delay_s: float = 5.0,
                 metric_delay_s: float = 0.0):
        if not tiers:
            raise ValueError("at least one tier is required")
        self.tiers = tuple(tiers)
        self.window_s = window_s
        self.visibility_delay_s = visibility_delay_s
        self.metric_delay_s = metric_delay_s

    # -- column bookkeeping ---------------------------------------------------------------
    def tier_names(self) -> list[str]:
        return [t.name for t in self.tiers]

    def columns_up_to(self, tier: str, columns: Iterable[str]) -> list[str]:
        names = self.tier_names()
        allowed = set(names[: names.index(tier) + 1])
        return [c for c in columns
                if c.startswith(REQUEST_PREFIX) or c.split(":", 1)[0] in allowed]

    # -- extraction -------------------------------------------------------------------------
    def features(self, t_s: float, *, metrics: Iterable[MetricSample], traces: Iterable[Trace]) -> dict[str, float]:
        out: dict[str, float] = {}
        self._metric_features(t_s, metrics, out)
        visible = self.visible_traces(t_s, traces)
        for tier in self.tiers:
            if tier.trace_hops:
                self._hop_features(tier.name, visible, out)
            if tier.span_attributes:
                self._attribute_features(tier.name, tier.span_attributes, visible, out)
        return out

    def visible_traces(self, t_s: float, traces: Iterable[Trace]) -> list[Trace]:
        lo = t_s - self.window_s
        return [tr for tr in traces if lo <= tr.end_s + self.visibility_delay_s < t_s]

    def _owner(self, sample: MetricSample) -> str | None:
        for tier in self.tiers:
            if any(sel.matches(sample) for sel in tier.metrics):
                return tier.name
        return None

    def _metric_features(self, t_s: float, metrics: Iterable[MetricSample], out: dict) -> None:
        """Gauges give their last value, mean and slope. Cumulative counters give only their rate
        (with Prometheus reset handling), because a counter's level grows with the age of the
        process and would act as a clock. A histogram's ``_sum`` and ``_count`` together also
        give the mean observation over the window."""
        lo, hi = t_s - self.window_s, t_s - self.metric_delay_s
        series: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        counters: dict[tuple[str, str], tuple[str, Mapping[str, str]]] = {}
        for s in metrics:
            if lo <= s.t_s < hi:
                owner = self._owner(s)
                if owner is not None:
                    series[(owner, s.series)].append((s.t_s, s.value))
                    if s.is_counter:
                        counters[(owner, s.series)] = (s.name, s.labels)
        increases: dict[tuple[str, str, frozenset], float] = {}
        for (tier, key), points in series.items():
            points.sort()
            values = np.array([v for _, v in points], dtype=float)
            span = points[-1][0] - points[0][0]
            if (tier, key) in counters:
                if len(points) >= 2 and span > 0:
                    steps = np.diff(values)
                    increase = float(np.where(steps >= 0, steps, values[1:]).sum())
                    out[f"{tier}:metric:{key}:rate"] = increase / span
                    name, labels = counters[(tier, key)]
                    increases[(tier, name, frozenset(labels.items()))] = increase
                continue
            out[f"{tier}:metric:{key}:last"] = float(values[-1])
            out[f"{tier}:metric:{key}:mean"] = float(values.mean())
            if len(points) >= 2 and span > 0:
                out[f"{tier}:metric:{key}:slope"] = float((values[-1] - values[0]) / span)
        for (tier, name, labels), total in increases.items():
            if name.endswith("_sum"):
                base = name[: -len("_sum")]
                count = increases.get((tier, f"{base}_count", labels))
                if count:
                    out[f"{tier}:metric:{series_key(base, dict(labels))}:window_mean"] = total / count

    @staticmethod
    def _hop_features(tier: str, visible: list[Trace], out: dict) -> None:
        hops: dict[str, list[float]] = defaultdict(list)
        errors: dict[str, int] = defaultdict(int)
        for tr in visible:
            for s in tr.spans:
                key = f"{s.service}/{s.name}"
                hops[key].append(s.duration_s)
                errors[key] += int(s.status_error)
        for key, durations in hops.items():
            d = np.array(durations)
            out[f"{tier}:hop:{key}:count"] = len(durations)
            out[f"{tier}:hop:{key}:mean_s"] = float(d.mean())
            out[f"{tier}:hop:{key}:p95_s"] = float(np.quantile(d, 0.95))
            out[f"{tier}:hop:{key}:error_frac"] = errors[key] / len(durations)

    @staticmethod
    def _attribute_features(tier: str, names: Sequence[str], visible: list[Trace], out: dict) -> None:
        for name in names:
            seen = sorted(((s.end_ns, s.attributes[name]) for tr in visible for s in tr.spans
                           if name in s.attributes), key=lambda p: p[0])
            if not seen:
                continue
            values = [v for _, v in seen]
            last = values[-1]
            if all(isinstance(v, bool) for v in values):
                out[f"{tier}:attr:{name}:frac"] = sum(values) / len(values)
                out[f"{tier}:attr:{name}:last"] = float(last)
            elif all(isinstance(v, (int, float)) for v in values):
                out[f"{tier}:attr:{name}:mean"] = float(np.mean(values))
                out[f"{tier}:attr:{name}:last"] = float(last)
            else:
                for v in sorted({str(x) for x in values}):
                    out[f"{tier}:attr:{name}={v}:frac"] = sum(str(x) == v for x in values) / len(values)
                    out[f"{tier}:attr:{name}={v}:last"] = float(str(last) == v)
