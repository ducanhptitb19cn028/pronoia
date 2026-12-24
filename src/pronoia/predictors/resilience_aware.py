"""Resilience-aware predictor: the declared breaker, compiled and replayed, decides the mode.

For a request of a class that reaches the guarded call:
  * if the replayed breaker would reject the call, the fallback is (almost) certain;
  * otherwise the failure probability is the recent failure rate of guarded calls plus the
    timeout risk of the calls that did not fail.
Classes that never reach the guarded call, and tiers below the replay tier, get climatology.
The predictor reads only ``res:`` columns and the class; it learns nothing but the class map.
"""
from __future__ import annotations

import math
from typing import Hashable, Sequence

import numpy as np

from pronoia.domain.behaviour import Mode
from pronoia.domain.resilience import FailureMode
from pronoia.predictors.climatology import ClimatologyCategorical, ClimatologyLatency

CLAMP = 1e-3     # rare events missing from recent history must not cost unbounded loss


class ResilienceAwareMode:
    name = "resilience"

    def __init__(self, failure_mode: FailureMode, outcome: bool = False):
        self.failure_mode = failure_mode
        self.outcome = outcome
        if outcome:
            self.fail_label, self.ok_label = "False", "True"
        else:
            self.fail_label, self.ok_label = failure_mode.failure_label.value, Mode.NORMAL.value

    def _col(self, columns: Sequence[str], suffix: str) -> int | None:
        return next((i for i, c in enumerate(columns) if c.startswith("res:") and c.endswith(":" + suffix)), None)

    def fit(self, X, y: Sequence[Hashable], groups, columns):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        self.idx = {k: self._col(columns, k) for k in ("permit", "failure_rate", "timeout_risk")}
        entry = next((i for i, c in enumerate(columns) if c == "meta:entry"), None)
        guarded: dict[str, list[float]] = {}
        for i, g in enumerate(groups):
            if entry is not None:
                flag = X[i, entry]
            else:
                p = self.idx["permit"]
                flag = 0.0 if p is None or math.isnan(X[i, p]) else 1.0
            guarded.setdefault(g, []).append(0.0 if math.isnan(flag) else flag)
        self.guarded = {g for g, v in guarded.items() if np.mean(v) > 0.5}
        self.fallback = ClimatologyCategorical().fit(X, y, groups, columns)
        return self

    def predict_proba(self, X, groups):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        base = self.fallback.predict_proba(X, groups)
        out = []
        for i, g in enumerate(groups):
            p_i, f_i, t_i = (self.idx[k] for k in ("permit", "failure_rate", "timeout_risk"))
            if g not in self.guarded or p_i is None or math.isnan(X[i, p_i]):
                out.append(base[i])
                continue
            if X[i, p_i] < 0.5:
                q = 1.0
            else:
                fr = 0.0 if f_i is None or math.isnan(X[i, f_i]) else X[i, f_i]
                tr = 0.0 if t_i is None or math.isnan(X[i, t_i]) else X[i, t_i]
                q = fr + (1.0 - fr) * tr
            q = min(max(q, CLAMP), 1.0 - CLAMP)
            out.append({self.fail_label: q, self.ok_label: 1.0 - q})
        return out


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, levels: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(levels, cw, v)


class ResilienceAwareLatency:
    """Latency along the guarded path, composed by Monte-Carlo simulation.

    Each guarded request splits into the guarded call and the rest of its path. From training
    spans the predictor learns, per class, three paths: a successful call, a failed call and no
    call (breaker open, fallback). At prediction time the replayed breaker decides between the
    open path and the other two, mixed by the failure probability of the mode predictor. The
    successful call is rescaled by the median duration of recently visible calls, an online
    estimate that follows injected slow-downs. Realised facts (``meta:`` columns) are read only
    when fitting, never when predicting.
    """
    name = "resilience"

    def __init__(self, levels: np.ndarray, samples: int = 2000, seed: int = 0):
        self.levels = np.asarray(levels, dtype=float)
        self.samples, self.seed = samples, seed

    @staticmethod
    def _res(columns, suffix):
        return next((i for i, c in enumerate(columns) if c.startswith("res:") and c.endswith(":" + suffix)), None)

    def fit(self, X, y, groups, columns):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        y = np.asarray(y, dtype=float)
        col = {c: i for i, c in enumerate(columns)}
        self.idx = {k: self._res(columns, k) for k in ("permit", "failure_rate", "timeout_risk", "call_median_s")}
        meta = {k: col.get(f"meta:{k}") for k in ("entry", "call_s", "call_error", "rest_s")}
        self.fallback = ClimatologyLatency(self.levels).fit(X, y, groups, columns)
        rng = np.random.default_rng(self.seed)
        self.paths: dict[str, dict] = {}
        if meta["entry"] is None or meta["call_s"] is None or meta["rest_s"] is None:
            return self
        get = lambda i, k: np.nan if meta[k] is None else X[i, meta[k]]   # noqa: E731
        by_group: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            by_group.setdefault(g, []).append(i)
        for g, rows in by_group.items():
            if np.nanmean([get(i, "entry") for i in rows] or [np.nan]) <= 0.5:
                continue
            ok = [i for i in rows if not math.isnan(get(i, "call_s")) and get(i, "call_error") == 0.0]
            fail = [i for i in rows if not math.isnan(get(i, "call_s")) and get(i, "call_error") == 1.0]
            open_ = [i for i in rows if get(i, "entry") == 1.0 and math.isnan(get(i, "call_s"))]
            if len(ok) < 5:
                continue
            draw = lambda vals: rng.choice(np.asarray(vals, dtype=float), size=self.samples)   # noqa: E731
            call_ok = np.array([get(i, "call_s") for i in ok])
            median = float(np.median(call_ok))
            rest_ok = [get(i, "rest_s") for i in ok]
            self.paths[g] = {
                "median": median,
                "rest_ok": draw(rest_ok),
                "call_ok": draw(call_ok / median),
                "fail": (draw([get(i, "rest_s") + get(i, "call_s") for i in fail]) if fail else draw(rest_ok)),
                "open": np.quantile(draw([get(i, "rest_s") for i in open_] if open_ else rest_ok), self.levels),
            }
        return self

    def predict_quantiles(self, X, groups):
        X = np.asarray(X, dtype=float).reshape(len(groups), -1)
        out = self.fallback.predict_quantiles(X, groups).copy()
        value = lambda i, k: np.nan if self.idx[k] is None else X[i, self.idx[k]]   # noqa: E731
        cache: dict[tuple, np.ndarray] = {}
        for i, g in enumerate(groups):
            path = self.paths.get(g)
            permit = value(i, "permit")
            if path is None or math.isnan(permit):
                continue
            if permit < 0.5:
                out[i] = path["open"]
                continue
            fr = value(i, "failure_rate")
            tr = value(i, "timeout_risk")
            fr = 0.0 if math.isnan(fr) else fr
            tr = 0.0 if math.isnan(tr) else tr
            q = min(max(fr + (1.0 - fr) * tr, 0.0), 1.0)
            recent = value(i, "call_median_s")
            scale = path["median"] if math.isnan(recent) or recent <= 0 else recent   # call_ok is normalised
            key = (g, round(q, 3), round(scale, 3))
            if key not in cache:
                ok = path["rest_ok"] + scale * path["call_ok"]
                vals = np.concatenate([ok, path["fail"]])
                w = np.concatenate([np.full(len(ok), (1.0 - q) / len(ok)), np.full(len(path["fail"]), q / len(path["fail"]))])
                cache[key] = _weighted_quantiles(vals, np.maximum(w, 1e-12), self.levels)
            out[i] = cache[key]
        return out
