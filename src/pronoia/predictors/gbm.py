"""Black-box gradient boosting: one quantile regressor per level, one multi-class classifier.

The request class is appended as a categorical column. Missing features are left as NaN,
which histogram gradient boosting handles natively.
"""
from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from pronoia.predictors.base import LEVELS


class _GroupEncoder:
    def fit(self, groups: Sequence[str]) -> "_GroupEncoder":
        self.codes = {g: i for i, g in enumerate(sorted(set(groups)))}
        return self

    def add(self, X: np.ndarray, groups: Sequence[str]) -> np.ndarray:
        col = np.array([self.codes.get(g, np.nan) for g in groups], dtype=float).reshape(-1, 1)
        return np.hstack([np.asarray(X, dtype=float).reshape(len(groups), -1), col])


class GBMLatency:
    name = "gbm"

    def __init__(self, levels: np.ndarray = LEVELS, max_iter: int = 200, learning_rate: float = 0.05,
                 random_state: int = 0, n_jobs: int = 1):
        self.levels = np.asarray(levels)
        self.kw = dict(max_iter=max_iter, learning_rate=learning_rate, random_state=random_state)
        # The regressors are independent and release the GIL while fitting, so threads share
        # the data instead of copying it; each fit is seeded, so the result does not depend on n_jobs.
        self.n_jobs = n_jobs

    def fit(self, X, y, groups, columns):
        self.enc = _GroupEncoder().fit(groups)
        Z = self.enc.add(X, groups)
        cat = np.zeros(Z.shape[1], dtype=bool)
        cat[-1] = True
        def one(q):
            return HistGradientBoostingRegressor(loss="quantile", quantile=float(q),
                                                 categorical_features=cat, **self.kw).fit(Z, y)
        if self.n_jobs == 1:
            self.models = [one(q) for q in self.levels]
        else:
            self.models = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(one)(q) for q in self.levels)
        return self

    def predict_quantiles(self, X, groups):
        Z = self.enc.add(X, groups)
        q = np.column_stack([m.predict(Z) for m in self.models])
        return np.sort(q, axis=1)          # non-crossing quantiles


class GBMCategorical:
    name = "gbm"

    def __init__(self, max_iter: int = 200, learning_rate: float = 0.05, random_state: int = 0,
                 n_jobs: int = 1):            # one model: n_jobs is accepted for a uniform setting
        self.kw = dict(max_iter=max_iter, learning_rate=learning_rate, random_state=random_state)

    def fit(self, X, y: Sequence[Hashable], groups, columns):
        y = list(y)
        self.labels = sorted(set(y), key=str)
        if len(self.labels) == 1:
            self.model = None
            return self
        self.enc = _GroupEncoder().fit(groups)
        Z = self.enc.add(X, groups)
        cat = np.zeros(Z.shape[1], dtype=bool)
        cat[-1] = True
        self.model = HistGradientBoostingClassifier(categorical_features=cat, **self.kw).fit(Z, np.array(y, dtype=object))
        return self

    def predict_proba(self, X, groups):
        if self.model is None:
            return [{self.labels[0]: 1.0} for _ in groups]
        P = self.model.predict_proba(self.enc.add(X, groups))
        classes = list(self.model.classes_)
        return [{c: float(p) for c, p in zip(classes, row)} for row in P]
