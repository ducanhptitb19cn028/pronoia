"""Climatology: the per-class marginal distribution from training data. Defines efficiency 0."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Hashable, Sequence

import numpy as np

from pronoia.predictors.base import LEVELS


class ClimatologyLatency:
    name = "climatology"

    def __init__(self, levels: np.ndarray = LEVELS):
        self.levels = np.asarray(levels)

    def fit(self, X, y, groups, columns):
        y = np.asarray(y, dtype=float)
        by_group: dict[str, list[float]] = defaultdict(list)
        for g, v in zip(groups, y):
            by_group[g].append(v)
        self._q = {g: np.quantile(v, self.levels) for g, v in by_group.items()}
        self._global = np.quantile(y, self.levels)
        return self

    def predict_quantiles(self, X, groups):
        return np.vstack([self._q.get(g, self._global) for g in groups])


class ClimatologyCategorical:
    name = "climatology"

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha       # additive (Jeffreys) smoothing keeps log-loss finite

    def fit(self, X, y: Sequence[Hashable], groups, columns):
        self._labels = sorted(set(y), key=str)
        counts: dict[str, Counter] = defaultdict(Counter)
        for g, label in zip(groups, y):
            counts[g][label] += 1
        self._p = {g: self._normalise(c) for g, c in counts.items()}
        self._global = self._normalise(Counter(y))
        return self

    def _normalise(self, c: Counter) -> dict[Hashable, float]:
        total = sum(c.values()) + self.alpha * len(self._labels)
        return {label: (c[label] + self.alpha) / total for label in self._labels}

    def predict_proba(self, X, groups):
        return [dict(self._p.get(g, self._global)) for g in groups]
