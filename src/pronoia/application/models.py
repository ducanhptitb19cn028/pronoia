"""The predictors of one target, fitted on one training set, on every tier.

Both the offline audit and the live analyser use this class, so they compare exactly the same
predictors. Which columns a predictor may read:

  climatology   the request class only (reported on every tier)
  persistence   ``pst:`` columns, from the first tier that carries traces
  gbm, mlp      ``T*:`` columns of the tier and the tiers below it, and ``req:`` columns
  resilience    ``res:`` columns replayed on allowed tiers; it learns its path components from
                ``meta:`` columns while fitting

``meta:`` columns are realised facts. They are masked (set to NaN) before any prediction, so no
predictor can use them, whatever it does.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from pronoia.application.dataset import Row
from pronoia.application.spec import AuditSpec
from pronoia.predictors.climatology import ClimatologyCategorical, ClimatologyLatency
from pronoia.predictors.gbm import GBMCategorical, GBMLatency
from pronoia.predictors.mlp import MLPCategorical, MLPLatency
from pronoia.predictors.persistence import PST_LEVELS, PersistenceCategorical, PersistenceLatency
from pronoia.predictors.resilience_aware import ResilienceAwareLatency, ResilienceAwareMode

PREDICTORS = ("climatology", "persistence", "gbm", "mlp", "resilience")
TARGETS = ("latency", "mode", "outcome")


def label(row: Row, target: str):
    b = row.behaviour
    if target == "latency":
        return b.latency_s
    if target == "mode":
        return b.mode.value
    return None if b.outcome is None else str(bool(b.outcome))


def _matrix(rows: Sequence[Row], columns: Sequence[str], *, mask_meta: bool) -> np.ndarray:
    index = {c: i for i, c in enumerate(columns)}
    X = np.full((len(rows), len(columns)), np.nan)
    for i, r in enumerate(rows):
        for k, v in r.features.items():
            j = index.get(k)
            if j is not None and not (mask_meta and k.startswith("meta:")):
                X[i, j] = v
    return X


class ModelSet:
    def __init__(self, spec: AuditSpec, target: str, levels: np.ndarray,
                 predictors: Sequence[str] = PREDICTORS, params: dict | None = None):
        self.spec, self.target = spec, target
        self.levels = np.asarray(levels)
        self.predictors = tuple(predictors)
        self.params = params or {}
        self.tiers = spec.features.tier_names()
        trace_tiers = [t.name for t in spec.features.tiers if t.trace_hops]
        self.persistence_from = self.tiers.index(trace_tiers[0]) if trace_tiers else None
        self.latency = target == "latency"

    # -- columns each predictor may read ------------------------------------------------------
    def _resilience_columns(self, tier_index: int) -> list[str]:
        allowed = set(self.tiers[: tier_index + 1])
        return [c for c in self.columns
                if (c.startswith("res:") and c.split(":")[1] in allowed) or c.startswith("meta:")]

    def _plan(self) -> list[tuple[str, str, list[str]]]:
        plan = []
        for k, tier in enumerate(self.tiers):
            if "persistence" in self.predictors and self.persistence_from is not None and k >= self.persistence_from:
                plan.append(("persistence", tier, [c for c in self.columns if c.startswith("pst:")]))
            for name in ("gbm", "mlp"):
                if name in self.predictors:
                    plan.append((name, tier, self.spec.features.columns_up_to(tier, self.columns)))
            if "resilience" in self.predictors and self.spec.resilience is not None:
                cols = self._resilience_columns(k)
                if any(c.startswith("res:") for c in cols):
                    plan.append(("resilience", tier, cols))
        return plan

    def _new(self, name: str):
        p = self.params
        if self.latency:
            return {"persistence": lambda: PersistenceLatency(self.levels),
                    "gbm": lambda: GBMLatency(self.levels, **p.get("gbm", {})),
                    "mlp": lambda: MLPLatency(self.levels, **p.get("mlp", {})),
                    "resilience": lambda: ResilienceAwareLatency(self.levels, **p.get("resilience", {}))}[name]()
        prefix = "pst:mode=" if self.target == "mode" else "pst:outcome="
        n_col = "pst:n" if self.target == "mode" else "pst:outcome_n"
        return {"persistence": lambda: PersistenceCategorical(prefix, n_column=n_col),
                "gbm": lambda: GBMCategorical(**p.get("gbm", {})),
                "mlp": lambda: MLPCategorical(**p.get("mlp", {})),
                "resilience": lambda: ResilienceAwareMode(self.spec.resilience.failure_mode,
                                                          outcome=self.target == "outcome")}[name]()

    # -- fit / predict ---------------------------------------------------------------------------
    def fit(self, rows: Sequence[Row]) -> "ModelSet":
        rows = [r for r in rows if label(r, self.target) is not None]
        if not rows:
            raise ValueError(f"no labelled rows for target {self.target!r}")
        self.columns = sorted({k for r in rows for k in r.features})
        X = _matrix(rows, self.columns, mask_meta=False)
        y = [label(r, self.target) for r in rows]
        y = np.array(y, dtype=float) if self.latency else np.array(y, dtype=object)
        groups = [r.behaviour.request_class for r in rows]
        self.climatology = (ClimatologyLatency(self.levels) if self.latency else ClimatologyCategorical()).fit(
            X[:, :0], y, groups, [])
        self.models = []
        for name, tier, cols in self._plan():
            idx = [self.columns.index(c) for c in cols]
            self.models.append((name, tier, idx, self._new(name).fit(X[:, idx], y, groups, cols)))
        self.n_train = len(rows)
        return self

    def predict(self, rows: Sequence[Row]) -> dict[tuple[str, str], list]:
        X = _matrix(rows, self.columns, mask_meta=True)
        groups = [r.behaviour.request_class for r in rows]
        out: dict[tuple[str, str], list] = {}
        base = self._call(self.climatology, X[:, :0], groups)
        if "climatology" in self.predictors:
            for tier in self.tiers:
                out[("climatology", tier)] = base
        for name, tier, idx, model in self.models:
            out[(name, tier)] = self._call(model, X[:, idx], groups)
        self.last_climatology = base
        return out

    def predict_climatology(self, rows: Sequence[Row]) -> list:
        return self._call(self.climatology, np.zeros((len(rows), 0)), [r.behaviour.request_class for r in rows])

    def _call(self, model, X, groups) -> list:
        if self.latency:
            return list(model.predict_quantiles(X, groups))
        return model.predict_proba(X, groups)
