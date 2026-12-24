"""Persistence: the behaviour of the same class in the last window predicts the next request.

The dataset stores, for every request, summaries of the visible requests of its class in the
window before it arrived (``pst:`` columns). Persistence returns their empirical distribution,
and falls back to climatology when too few requests were visible.
"""
from __future__ import annotations

import math
from typing import Hashable, Sequence

import numpy as np

from pronoia.domain.scoring import quantile_levels
from pronoia.predictors.climatology import ClimatologyCategorical, ClimatologyLatency

PST_LEVELS = quantile_levels(19)     # grid on which recent latency quantiles are stored
MIN_RECENT = 3


def _index(columns: Sequence[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(columns)}


class PersistenceLatency:
    name = "persistence"

    def __init__(self, levels: np.ndarray):
        self.levels = np.asarray(levels)

    def fit(self, X, y, groups, columns):
        idx = _index(columns)
        self.n_col = idx.get("pst:n")
        self.q_cols = [idx.get(f"pst:lat_q{j}") for j in range(1, len(PST_LEVELS) + 1)]
        self.fallback = ClimatologyLatency(self.levels).fit(X, y, groups, columns)
        return self

    def predict_quantiles(self, X, groups):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        out = self.fallback.predict_quantiles(X, groups).copy()
        if self.n_col is None or any(c is None for c in self.q_cols):
            return out
        for i in range(len(groups)):
            n = X[i, self.n_col]
            grid = X[i, self.q_cols]
            if math.isnan(n) or n < MIN_RECENT or np.isnan(grid).any():
                continue
            out[i] = np.interp(self.levels, PST_LEVELS, grid)
        return out


class PersistenceCategorical:
    name = "persistence"

    def __init__(self, prefix: str, alpha: float = 0.5, n_column: str = "pst:n"):
        self.prefix = prefix          # "pst:mode=" or "pst:outcome="
        self.alpha = alpha
        self.n_column = n_column      # "pst:outcome_n" for outcomes: only labelled requests count

    def fit(self, X, y: Sequence[Hashable], groups, columns):
        idx = _index(columns)
        self.n_col = idx.get(self.n_column)
        self.labels = sorted(set(y), key=str)
        self.cols = {lab: idx.get(f"{self.prefix}{lab}") for lab in self.labels}
        self.fallback = ClimatologyCategorical(self.alpha).fit(X, y, groups, columns)
        return self

    def predict_proba(self, X, groups):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        base = self.fallback.predict_proba(X, groups)
        out = []
        for i in range(len(groups)):
            n = np.nan if self.n_col is None else X[i, self.n_col]
            if math.isnan(n) or n < MIN_RECENT:
                out.append(base[i])
                continue
            counts = {lab: (0.0 if c is None or math.isnan(X[i, c]) else X[i, c] * n)
                      for lab, c in self.cols.items()}
            total = sum(counts.values()) + self.alpha * len(self.labels)
            out.append({lab: (v + self.alpha) / total for lab, v in counts.items()})
        return out
