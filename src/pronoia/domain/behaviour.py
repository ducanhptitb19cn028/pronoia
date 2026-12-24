"""Service behaviour: what a request did, read from its trace.

Behaviour is the triple (latency, mode, outcome). Latency and mode come from the trace
alone, through declarative rules over semantic-convention attributes. The outcome needs a
reference answer and arrives later as a label.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal

from pronoia.domain.telemetry import Span, Trace


class Mode(str, Enum):
    NORMAL = "normal"
    DEGRADED = "degraded"     # served by a fallback (fail-open)
    REJECTED = "rejected"     # failure surfaced to the caller (fail-closed, 5xx, 429)
    TIMEOUT = "timeout"


Scope = Literal["root", "any"]
Op = Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "exists", "contains"]


@dataclass(frozen=True)
class Condition:
    scope: Scope
    attribute: str
    op: Op = "eq"
    value: Any = None

    def _holds_on(self, span: Span) -> bool:
        if self.attribute not in span.attributes:
            return False
        v = span.attributes[self.attribute]
        try:
            match self.op:
                case "exists":
                    return True
                case "eq":
                    return v == self.value
                case "ne":
                    return v != self.value
                case "gt":
                    return float(v) > float(self.value)
                case "gte":
                    return float(v) >= float(self.value)
                case "lt":
                    return float(v) < float(self.value)
                case "lte":
                    return float(v) <= float(self.value)
                case "in":
                    return v in self.value
                case "contains":
                    return str(self.value).lower() in str(v).lower()
        except (TypeError, ValueError):
            return False
        return False

    def holds(self, trace: Trace) -> bool:
        if self.scope == "root":
            return self._holds_on(trace.root())
        return any(self._holds_on(s) for s in trace.spans)


@dataclass(frozen=True)
class ModeRule:
    mode: Mode
    when: tuple[Condition, ...] = ()     # all must hold; empty means "always"

    def matches(self, trace: Trace) -> bool:
        return all(c.holds(trace) for c in self.when)


def default_mode_rules() -> tuple[ModeRule, ...]:
    """Rules over stable HTTP conventions plus the proposed ``resilience.*`` attributes."""
    return (
        ModeRule(Mode.REJECTED, (Condition("root", "http.response.status_code", "gte", 500),)),
        ModeRule(Mode.REJECTED, (Condition("root", "http.response.status_code", "eq", 429),)),
        ModeRule(Mode.TIMEOUT, (Condition("root", "error.type", "contains", "timeout"),)),
        ModeRule(Mode.DEGRADED, (Condition("any", "resilience.degraded", "eq", True),)),
        ModeRule(Mode.NORMAL),
    )


@dataclass(frozen=True)
class ClassKey:
    """Request class = root-span attribute values joined by spaces; falls back to the span name."""

    attributes: tuple[str, ...] = ("http.request.method", "http.route")

    def of(self, root: Span) -> str:
        parts = [str(root.attributes[a]) for a in self.attributes if a in root.attributes]
        return " ".join(parts) if len(parts) == len(self.attributes) and parts else root.name


@dataclass(frozen=True)
class Behaviour:
    trace_id: str
    request_class: str
    arrival_s: float
    latency_s: float
    mode: Mode
    outcome: bool | None = None

    @property
    def visible_at_s(self) -> float:
        return self.arrival_s + self.latency_s

    def with_outcome(self, outcome: bool) -> "Behaviour":
        return replace(self, outcome=outcome)


class BehaviourExtractor:
    """``completion_classes``: asynchronous classes whose latency runs from the root span's
    start to the end of the whole trace (the work a submit starts ends after the submit
    returns); every other class takes the root span's duration."""

    def __init__(self, class_key: ClassKey, mode_rules: tuple[ModeRule, ...],
                 completion_classes: frozenset[str] = frozenset()):
        if not mode_rules:
            raise ValueError("at least one mode rule is required")
        self._class_key = class_key
        self._rules = mode_rules
        self.completion_classes = frozenset(completion_classes)

    def extract(self, trace: Trace) -> Behaviour:
        root = trace.root()
        cls = self._class_key.of(root)
        mode = next((r.mode for r in self._rules if r.matches(trace)), Mode.NORMAL)
        latency = trace.end_s - root.start_s if cls in self.completion_classes else root.duration_s
        return Behaviour(trace.trace_id, cls, root.start_s, latency, mode)
