"""Replicate floor: what identical requests under one configuration still disagree about.

Probe requests that are identical, issued under a fixed configuration, differ only by noise
that no telemetry about that configuration can remove. Scoring each probe against the
empirical distribution of the *other* probes (leave-one-out) estimates the expected score of
the true distribution for that configuration, that is, its floor. It needs no declared noise
law, so it applies where the exact floor does not: to non-AI classes and to real LLMs.
"""
from __future__ import annotations

from collections import Counter
from typing import Hashable, Mapping, Sequence

import numpy as np

from pronoia.domain.scoring import crps_quantiles, log_loss_bits


def replicate_floor_latency(values: Sequence[float], levels: np.ndarray) -> float:
    y = np.sort(np.asarray(values, dtype=float))
    n = len(y)
    scores = []
    for i in range(n):
        others = np.delete(y, i)
        scores.append(crps_quantiles(levels, np.quantile(others, levels), y[i]))
    return float(np.mean(scores))


def replicate_floor_categorical(labels: Sequence[Hashable], alpha: float = 0.5) -> float:
    counts = Counter(labels)
    k, n = len(counts), len(labels)
    total = (n - 1) + alpha * k
    scores = []
    for label, c in counts.items():
        p = {lab: (counts[lab] - (lab == label) + alpha) / total for lab in counts}
        scores.extend([log_loss_bits(p, label)] * c)
    return float(np.mean(scores))


def replicate_floor(groups: Mapping[str, Sequence], kind: str, levels: np.ndarray, *,
                    min_size: int = 5) -> tuple[float | None, int]:
    """Pool the per-group estimates, weighted by group size. Returns (floor, requests used)."""
    total, n = 0.0, 0
    for values in groups.values():
        if len(values) < min_size:
            continue
        est = (replicate_floor_latency(values, levels) if kind == "latency"
               else replicate_floor_categorical(values))
        total += est * len(values)
        n += len(values)
    return (total / n, n) if n else (None, 0)
