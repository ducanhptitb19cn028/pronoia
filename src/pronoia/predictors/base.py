"""Predictor interfaces. Latency predictors output quantiles; categorical predictors output a
probability for every label. ``columns`` names the columns of ``X`` so a predictor can pick
the ones it is entitled to."""
from __future__ import annotations

from typing import Hashable, Protocol, Sequence

import numpy as np

from pronoia.domain.scoring import quantile_levels

LEVELS = quantile_levels(19)


class LatencyPredictor(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray, groups: Sequence[str], columns: Sequence[str]) -> "LatencyPredictor": ...

    def predict_quantiles(self, X: np.ndarray, groups: Sequence[str]) -> np.ndarray: ...


class CategoricalPredictor(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: Sequence[Hashable], groups: Sequence[str], columns: Sequence[str]) -> "CategoricalPredictor": ...

    def predict_proba(self, X: np.ndarray, groups: Sequence[str]) -> list[dict[Hashable, float]]: ...
