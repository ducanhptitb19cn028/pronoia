"""The hindsight oracle: the best prediction available to anyone who knows everything except
the random draws of the declared noise.

Because those draws are independent of all telemetry, the oracle's expected score is a lower
bound on the expected score of every predictor on every telemetry tier (a proper score's
Bayes risk cannot rise when information is added). The latency oracle additionally knows the
realised mode; extra information only lowers its score, so the bound stays valid.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import norm

from pronoia.domain.behaviour import Mode
from pronoia.domain.noise import LognormalLatency
from pronoia.domain.resilience import FailureMode
from pronoia.domain.scoring import crps_lognormal, crps_samples

_MC_SAMPLES = 20_000


def latency_floor_crps(model: LognormalLatency, ai_durations_s: Sequence[float],
                       output_tokens: Sequence[int], extra_s: float) -> float:
    """Oracle CRPS for one request's end-to-end latency.

    Everything except the noise draws is treated as known, so the request's latency is
    ``realised - sum(draws) + sum(fresh draws)`` and only the draws are scored.
    """
    k = len(ai_durations_s)
    if k == 0:
        return 0.0
    if k == 1:
        draw = ai_durations_s[0] - model.shift(output_tokens[0], extra_s)
        return crps_lognormal(model.mu, model.sigma, draw)
    realised = sum(d - model.shift(n, extra_s) for d, n in zip(ai_durations_s, output_tokens))
    # Sum of k independent lognormals has no closed form: score against a fixed
    # stratified sample (deterministic, so the floor is reproducible).
    grid = (np.arange(_MC_SAMPLES) + 0.5) / _MC_SAMPLES
    rng = np.random.default_rng(0)
    total = np.zeros(_MC_SAMPLES)
    for _ in range(k):
        total += np.exp(model.mu + model.sigma * norm.ppf(rng.permutation(grid)))
    return crps_samples(total, realised)


def oracle_draw_quantiles(model: LognormalLatency, k: int, levels: np.ndarray) -> np.ndarray:
    """Quantiles of the sum of ``k`` independent draws of the declared noise.

    Scoring the realised sum against these quantiles with the quantile score gives the floor
    for quantile forecasts: the average pinball loss over fixed levels is itself a proper score
    for those quantiles, so the true quantiles minimise it.
    """
    levels = np.asarray(levels, dtype=float)
    if k <= 0:
        return np.zeros_like(levels)
    if k == 1:
        return np.exp(model.mu + model.sigma * norm.ppf(levels))
    grid = (np.arange(_MC_SAMPLES) + 0.5) / _MC_SAMPLES
    rng = np.random.default_rng(0)
    total = np.zeros(_MC_SAMPLES)
    for _ in range(k):
        total += np.exp(model.mu + model.sigma * norm.ppf(rng.permutation(grid)))
    return np.quantile(total, levels)


def mode_oracle(model: LognormalLatency, *, permitted: bool, error_rate: float, timeout_s: float,
                upstream_s: float, output_tokens: int, extra_s: float,
                failure_mode: FailureMode) -> dict[Mode, float]:
    """Oracle distribution of the mode of a request that reaches a guarded AI call.

    If the breaker does not permit the call, the fallback is certain. Otherwise the call fails
    with the injected error rate, or times out if the noise draw exceeds the time left.
    """
    fail = failure_mode.failure_label
    if not permitted:
        return {fail: 1.0}
    q = error_rate + (1.0 - error_rate) * model.exceedance(timeout_s - upstream_s, output_tokens, extra_s)
    q = min(max(q, 0.0), 1.0)
    return {fail: q, Mode.NORMAL: 1.0 - q}
