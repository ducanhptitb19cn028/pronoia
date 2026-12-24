"""What an audit needs to know about a system, all of it declarative.

Pronoia never imports application code. Everything system-specific is declared here: how to
classify requests and read their mode, which telemetry forms each tier, which spans carry a
known noise source (optional), and which calls a resilience mechanism guards (optional).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pronoia.domain.behaviour import BehaviourExtractor
from pronoia.domain.noise import NoiseDeclaration
from pronoia.domain.resilience import BreakerConfig, FailureMode
from pronoia.domain.telemetry import SpanSelector
from pronoia.domain.tiers import FeatureExtractor


@dataclass(frozen=True)
class ResilienceSpec:
    entry: SpanSelector            # span of the component that owns the breaker (e.g. gateway server span)
    guarded_call: SpanSelector     # outbound call the breaker guards (absent when the breaker rejects)
    breaker: BreakerConfig
    failure_mode: FailureMode = FailureMode.FAIL_OPEN
    timeout_s: float = 10.0
    source_tier: str | None = None  # tier whose traces feed the replay; default: first trace tier


@dataclass(frozen=True)
class AuditSpec:
    extractor: BehaviourExtractor
    features: FeatureExtractor
    noise: tuple[NoiseDeclaration, ...] = ()
    resilience: ResilienceSpec | None = None
    outcome_from_mode: bool = False     # outcome is wrong exactly when the guarded call failed
    span_bytes_base: int = 150          # byte model for telemetry volume (per span, before attributes)
    metric_point_bytes: int = 40
    mode_rules: tuple = field(default=(), compare=False)
    replicate_attribute: str | None = None   # root attribute naming a group of identical probe requests

    def replay_tier(self) -> str | None:
        if self.resilience is None:
            return None
        if self.resilience.source_tier:
            return self.resilience.source_tier
        return next((t.name for t in self.features.tiers if t.trace_hops), None)
