"""Strictly proper scoring rules (Gneiting & Raftery, 2007).

CRPS scores latency forecasts (in seconds, lower is better); log-loss in bits scores
categorical forecasts of mode and outcome. Both are proper, so the true predictive
distribution minimises their expectation, which is what makes the floor meaningful.
"""
from __future__ import annotations

import math
from typing import Hashable, Mapping

import numpy as np
from scipy.stats import norm

DEFAULT_EPS = 1e-9


def crps_samples(samples: np.ndarray, y: float) -> float:
    """CRPS of the empirical distribution of ``samples``: E|X-y| - 1/2 E|X-X'|."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = x.size
    if n == 0:
        raise ValueError("no samples")
    term1 = np.mean(np.abs(x - y))
    weights = 2.0 * np.arange(1, n + 1) - n - 1.0
    term2 = np.sum(weights * x) / (n * n)          # = 1/2 E|X-X'|
    return float(term1 - term2)


def quantile_levels(k: int) -> np.ndarray:
    """``k`` equally spaced levels inside (0, 1): i/(k+1)."""
    return np.arange(1, k + 1) / (k + 1)


def crps_quantiles(levels: np.ndarray, values: np.ndarray, y: float) -> float:
    """CRPS approximated by twice the mean pinball loss over equally spaced levels."""
    levels = np.asarray(levels, dtype=float)
    values = np.sort(np.asarray(values, dtype=float))   # enforce non-crossing quantiles
    u = y - values
    pinball = np.where(u >= 0, levels * u, (levels - 1.0) * u)
    return float(2.0 * np.mean(pinball))


def crps_lognormal(mu: float, sigma: float, y: float, shift: float = 0.0) -> float:
    """Closed-form CRPS of ``shift + LogNormal(mu, sigma)`` at ``y``."""
    z = y - shift
    mean = math.exp(mu + 0.5 * sigma * sigma)
    half_mean_abs_diff = mean * (2.0 * norm.cdf(sigma / math.sqrt(2.0)) - 1.0)
    if z <= 0.0:
        return float(mean - z - half_mean_abs_diff)
    w = (math.log(z) - mu) / sigma
    return float(z * (2.0 * norm.cdf(w) - 1.0)
                 - 2.0 * mean * (norm.cdf(w - sigma) + norm.cdf(sigma / math.sqrt(2.0)) - 1.0))


def log_loss_bits(probs: Mapping[Hashable, float], observed: Hashable, eps: float = DEFAULT_EPS) -> float:
    """-log2 of the probability given to the observed label, clipped at ``eps``."""
    p = max(float(probs.get(observed, 0.0)), eps)
    return float(-math.log2(min(p, 1.0)))


def binary_entropy_bits(q: float) -> float:
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return float(-(q * math.log2(q) + (1.0 - q) * math.log2(1.0 - q)))
