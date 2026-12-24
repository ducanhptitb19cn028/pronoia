"""Declared noise: a stochastic component whose distribution the operator knows.

In a testbed, a controlled model tier (or any fault injector) draws latency and failures
from distributions set by the experimenter. Declaring that distribution lets Pronoia compute
the hindsight oracle and hence an exact lower bound on prediction loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.stats import norm

from pronoia.domain.telemetry import SpanSelector


@dataclass(frozen=True)
class LognormalLatency:
    """latency = LogNormal(median, sigma) + output_tokens * per_output_token_s + extra_s."""

    median_s: float
    sigma: float
    per_output_token_s: float = 0.0

    def __post_init__(self):
        if self.median_s <= 0 or self.sigma <= 0:
            raise ValueError("median and sigma must be positive")

    @property
    def mu(self) -> float:
        return math.log(self.median_s)

    def shift(self, output_tokens: int = 0, extra_s: float = 0.0) -> float:
        return output_tokens * self.per_output_token_s + extra_s

    def exceedance(self, threshold_s: float, output_tokens: int = 0, extra_s: float = 0.0) -> float:
        """P(latency > threshold_s)."""
        room = threshold_s - self.shift(output_tokens, extra_s)
        if room <= 0.0:
            return 1.0
        return float(1.0 - norm.cdf((math.log(room) - self.mu) / self.sigma))


@dataclass(frozen=True)
class NoiseDeclaration:
    """Which spans carry the declared noise, its latency law, and the failure-rate source."""

    selector: SpanSelector
    latency: LognormalLatency
    output_tokens_attribute: str = "gen_ai.usage.output_tokens"
    failure_rate_key: str | None = "error_rate"          # ground-truth key, e.g. chaos setting
    extra_latency_key: str | None = "extra_latency_s"    # ground-truth key
    defaults: dict = field(default_factory=dict)
