"""Prequential (predict-then-observe) scores over a sliding window: the live audit's memory.

Each completed request contributes one entry: the score of every predictor that predicted it,
the climatological score and the oracle's score. The summary of a window is the decomposition
of the window means, computed over the predictors that scored *every* request in the window,
so all of them are compared on the same requests.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from pronoia.domain.audit import best_by_tier, decompose, information_yield, significant_violation


@dataclass(frozen=True)
class Entry:
    t_s: float
    scores: Mapping[tuple[str, str], float]
    climatology: float
    floor: float | None


class Ledger:
    def __init__(self, horizon_s: float, tolerance: float = 1e-3):
        self.horizon_s, self.tolerance = horizon_s, tolerance
        self.entries: dict[str, list[Entry]] = defaultdict(list)

    def add(self, target: str, t_s: float, scores: Mapping[tuple[str, str], float], *,
            climatology: float, floor: float | None) -> None:
        self.entries[target].append(Entry(t_s, dict(scores), climatology, floor))

    def window(self, target: str, now: float) -> list[Entry]:
        lo = now - self.horizon_s
        kept = [e for e in self.entries.get(target, []) if e.t_s > lo]
        self.entries[target] = kept
        return [e for e in kept if e.t_s <= now]

    def risks(self, target: str, now: float) -> dict[tuple[str, str], float]:
        win = self.window(target, now)
        if not win:
            return {}
        common = set(win[0].scores)
        for e in win[1:]:
            common &= set(e.scores)
        return {k: float(np.mean([e.scores[k] for e in win])) for k in common}

    def best(self, target: str, now: float) -> tuple[str, str] | None:
        risks = self.risks(target, now)
        return min(risks, key=risks.get) if risks else None

    def summary(self, target: str, now: float, tiers: Sequence[str],
                volume_kb: Mapping[str, float] | None = None) -> dict | None:
        win = self.window(target, now)
        if not win:
            return None
        risks = self.risks(target, now)
        clim = float(np.mean([e.climatology for e in win]))
        floor = None if any(e.floor is None for e in win) else float(np.mean([e.floor for e in win]))
        def violation(key):
            return significant_violation([e.scores[key] - e.floor for e in win], tolerance=self.tolerance)

        rows = decompose(risks, tiers, climatology=clim, floor=floor, tolerance=self.tolerance,
                         violation=violation if floor is not None else None)
        out = {"requests": len(win), "climatology": clim, "floor": floor, "rows": [r.__dict__ for r in rows]}
        if volume_kb:
            out["information_yield"] = {t: v for t, v in information_yield(best_by_tier(risks), tiers, volume_kb=volume_kb)
                                        if not math.isnan(v)}
        return out
