"""Telemetry value objects, independent of any wire format (OTLP, Tempo, Prometheus).

Adapters in ``pronoia.infrastructure`` translate wire formats into these types; nothing in
the domain knows where telemetry came from, and nothing here imports application code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class SpanKind(str, Enum):
    UNSPECIFIED = "unspecified"
    INTERNAL = "internal"
    SERVER = "server"
    CLIENT = "client"
    PRODUCER = "producer"
    CONSUMER = "consumer"


@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    service: str
    name: str
    kind: SpanKind
    start_ns: int
    end_ns: int
    status_error: bool = False
    attributes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def start_s(self) -> float:
        return self.start_ns / 1e9

    @property
    def end_s(self) -> float:
        return self.end_ns / 1e9

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1e9


@dataclass(frozen=True)
class Trace:
    trace_id: str
    spans: tuple[Span, ...]

    def root(self) -> Span:
        """The span whose parent is absent from the trace (earliest, if several)."""
        ids = {s.span_id for s in self.spans}
        roots = [s for s in self.spans if not s.parent_span_id or s.parent_span_id not in ids]
        if not roots:
            raise ValueError(f"trace {self.trace_id} has no root span")
        return min(roots, key=lambda s: s.start_ns)

    @property
    def end_s(self) -> float:
        return max(s.end_ns for s in self.spans) / 1e9

    def find(self, predicate: Callable[[Span], bool]) -> list[Span]:
        return [s for s in self.spans if predicate(s)]

    def children(self, span: Span) -> list[Span]:
        return [s for s in self.spans if s.parent_span_id == span.span_id]


@dataclass(frozen=True)
class MetricSample:
    """One metric point. ``monotonic``: True for a cumulative counter (OTLP monotonic cumulative
    sum, cumulative histogram count/sum), False for a gauge or delta series, None if unknown, in
    which case the Prometheus naming convention decides (``_total``, ``_count``, ``_sum``, ``_bucket``)."""

    name: str
    labels: Mapping[str, str]
    t_s: float
    value: float
    monotonic: bool | None = None

    @property
    def is_counter(self) -> bool:
        return self.monotonic if self.monotonic is not None else self.name.endswith(COUNTER_SUFFIXES)

    @property
    def series(self) -> str:
        return series_key(self.name, self.labels)


COUNTER_SUFFIXES = ("_total", "_count", "_sum", "_bucket")


def series_key(name: str, labels: Mapping[str, str]) -> str:
    inner = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
    return f"{name}{{{inner}}}"


@dataclass(frozen=True)
class SpanSelector:
    """Selects spans by service, kind and attribute equality. Empty fields match anything."""

    service: str | None = None
    kind: SpanKind | None = None
    name: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def matches(self, span: Span) -> bool:
        if self.service is not None and span.service != self.service:
            return False
        if self.kind is not None and span.kind is not self.kind:
            return False
        if self.name is not None and span.name != self.name:
            return False
        return all(span.attributes.get(k) == v for k, v in self.attributes.items())
