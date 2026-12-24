"""Run the predictability audit over one or more datasets (offline).

Evaluation never scores a request with a model that saw its run: with several runs each run is
held out in turn (leave-one-run-out); with a single run the last ``1 - train_fraction`` of it,
in time order, is held out. The floor is scored on exactly the same held-out requests.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np

from pronoia.application.dataset import Dataset, Row
from pronoia.application.models import PREDICTORS, TARGETS, ModelSet, label
from pronoia.application.spec import AuditSpec
from pronoia.domain.audit import best_by_tier, decompose, information_yield, significant_violation
from pronoia.domain.oracle import oracle_draw_quantiles
from pronoia.domain.replicate import replicate_floor
from pronoia.domain.scoring import crps_quantiles, log_loss_bits, quantile_levels


def _folds(datasets: Sequence[Dataset], train_fraction: float) -> list[tuple[list[int], list[int]]]:
    offsets, n = [], 0
    for d in datasets:
        offsets.append((n, n + len(d.rows)))
        n += len(d.rows)
    if len(datasets) >= 2:
        return [([i for j, (a, b) in enumerate(offsets) if j != k for i in range(a, b)], list(range(lo, hi)))
                for k, (lo, hi) in enumerate(offsets)]
    rows = datasets[0].rows
    order = sorted(range(len(rows)), key=lambda i: rows[i].behaviour.arrival_s)
    cut = int(len(order) * train_fraction)
    return [(order[:cut], order[cut:])]


def score(target: str, levels: np.ndarray, prediction, observed) -> float:
    if target == "latency":
        return crps_quantiles(levels, prediction, observed)
    return log_loss_bits(prediction, observed)


class OracleQuantiles:
    """Quantiles of the oracle's latency law, cached per (declaration, number of draws)."""

    def __init__(self, levels: np.ndarray):
        self.levels, self.cache = levels, {}

    def __call__(self, row: Row) -> np.ndarray:
        key = (id(row.noise), len(row.ai_draws))
        if key not in self.cache:
            self.cache[key] = oracle_draw_quantiles(row.noise.latency, len(row.ai_draws), self.levels)
        return self.cache[key]


def floor_score(row: Row, target: str, levels: np.ndarray, oracle_q: OracleQuantiles) -> float | None:
    """The hindsight oracle's score on one request; None where no noise is declared."""
    observed = label(row, target)
    if target == "latency":
        if row.noise is None:
            return None
        return crps_quantiles(levels, oracle_q(row), float(sum(row.ai_draws)))
    dist = row.mode_oracle if target == "mode" else row.outcome_oracle
    return None if dist is None else log_loss_bits(dist, observed)


def replicate_estimate(rows: Sequence[Row], target: str, levels: np.ndarray, min_size: int = 5) -> dict | None:
    """Pool probe groups that share run, group and ground-truth setting (one configuration)."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        y = label(r, target)
        if r.replicate is not None and y is not None:
            groups[(r.run_id, r.replicate, r.setting)].append(y)
    value, n = replicate_floor({str(k): v for k, v in groups.items()}, target, levels, min_size=min_size)
    return None if value is None else {"value": value, "requests": n, "groups": sum(len(v) >= min_size for v in groups.values())}


def run_audit(spec: AuditSpec, datasets: Sequence[Dataset], *, targets: Sequence[str] = TARGETS,
              predictors: Sequence[str] = PREDICTORS, quantile_count: int = 19,
              train_fraction: float = 0.7, floor_tolerance: float = 1e-3,
              gbm_params: dict | None = None, mlp_params: dict | None = None,
              resilience_params: dict | None = None) -> dict:
    params = {"gbm": gbm_params or {}, "mlp": mlp_params or {}, "resilience": resilience_params or {}}
    rows = [r for d in datasets for r in d.rows]
    groups = np.array([r.behaviour.request_class for r in rows], dtype=object)
    tiers = spec.features.tier_names()
    levels = quantile_levels(quantile_count)
    oracle_q = OracleQuantiles(levels)
    folds = _folds(datasets, train_fraction)
    volume = {t: float(np.mean([d.volume_kb.get(t, math.nan) for d in datasets])) for t in tiers}
    report = {"tiers": tiers, "runs": [d.run_id for d in datasets], "requests": len(rows),
              "folds": "leave-one-run-out" if len(datasets) >= 2 else f"time split, first {train_fraction:.0%} trains",
              "volume_kb": volume, "quantile_levels": levels.tolist(), "predictors": list(predictors),
              "targets": {}}

    for target in targets:
        keep = {i for i, r in enumerate(rows) if label(r, target) is not None}
        if not keep:
            continue
        scores: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
        clim, floor = {}, {}
        for train, test in folds:
            train = [i for i in train if i in keep]
            test = [i for i in test if i in keep]
            if not train or not test:
                continue
            ms = ModelSet(spec, target, levels, predictors, params).fit([rows[i] for i in train])
            test_rows = [rows[i] for i in test]
            for key, preds in ms.predict(test_rows).items():
                for i, p in zip(test, preds):
                    scores[key][i] = score(target, levels, p, label(rows[i], target))
            for i, p in zip(test, ms.predict_climatology(test_rows)):
                clim[i] = score(target, levels, p, label(rows[i], target))
                floor[i] = floor_score(rows[i], target, levels, oracle_q)

        if not clim:
            continue
        evaluated = sorted(clim)
        has_floor = all(floor[i] is not None for i in evaluated)
        risks = {k: float(np.mean(list(v.values()))) for k, v in scores.items()}
        clim_risk = float(np.mean([clim[i] for i in evaluated]))
        floor_risk = float(np.mean([floor[i] for i in evaluated])) if has_floor else None
        def violation(key):
            return significant_violation([scores[key][i] - floor[i] for i in scores[key]], tolerance=floor_tolerance)

        audit_rows = decompose(risks, tiers, climatology=clim_risk, floor=floor_risk, tolerance=floor_tolerance,
                               violation=violation if has_floor else None)
        report["targets"][target] = {
            "evaluated_requests": len(evaluated),
            "climatology": clim_risk,
            "floor": floor_risk,
            "replicate_floor": replicate_estimate([rows[i] for i in evaluated], target, levels),
            "rows": [r.__dict__ for r in audit_rows],
            "information_yield": dict(information_yield(best_by_tier(risks), tiers, volume_kb=volume)),
            "by_class": _grouped(evaluated, lambda i: groups[i], scores, clim, floor if has_floor else None),
            "by_run": {run: {**entry, "by_class": _grouped([i for i in evaluated if rows[i].run_id == run],
                                                           lambda i: groups[i], scores, clim,
                                                           floor if has_floor else None)}
                       for run, entry in _grouped(evaluated, lambda i: rows[i].run_id, scores, clim,
                                                  floor if has_floor else None).items()},
        }
    return report


def _grouped(evaluated, key, scores, clim, floor) -> dict:
    """Mean scores of the requests sharing a key (class, or run): the unit for per-class
    results and for confidence intervals over runs."""
    out: dict[str, dict] = {}
    for g in sorted({key(i) for i in evaluated}):
        idx = [i for i in evaluated if key(i) == g]
        entry = {"requests": len(idx), "climatology": float(np.mean([clim[i] for i in idx])),
                 "floor": float(np.mean([floor[i] for i in idx])) if floor is not None else None,
                 "risks": {}}
        for (pred, tier), s in scores.items():
            vals = [s[i] for i in idx if i in s]
            if vals:
                entry["risks"][f"{pred}@{tier}"] = float(np.mean(vals))
        out[g] = entry
    return out
