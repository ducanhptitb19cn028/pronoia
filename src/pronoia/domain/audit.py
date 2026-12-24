"""The predictability audit: split each predictor's loss into floor, telemetry gap and model gap.

    R(f, k) - R_floor = [R*(k) - R_floor]  +  [R(f, k) - R*(k)]
                         telemetry gap          model gap

R*(k), the Bayes risk on tier k, is estimated by the best predictor evaluated on that tier, so
the reported telemetry gap is an upper bound and the model gap a lower bound. A risk below the
floor is impossible in expectation if the noise declaration is right and nothing leaks. On a
finite set of requests a predictor can fall below the floor by chance, so a violation is flagged
only when the paired per-request shortfall is larger than ``tolerance`` and significant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

Z_VIOLATION = 3.0     # one-sided z for a significant shortfall below the floor
MIN_PAIRED = 30       # fewer paired requests than this cannot support the test


@dataclass(frozen=True)
class AuditRow:
    predictor: str
    tier: str
    risk: float
    telemetry_gap: float
    model_gap: float
    efficiency: float
    floor_violation: bool


def significant_violation(differences: Sequence[float], *, tolerance: float, z: float = Z_VIOLATION,
                          min_n: int = MIN_PAIRED) -> bool:
    """``differences`` are per-request (predictor score - oracle score) on the same requests."""
    d = np.asarray(differences, dtype=float)
    if d.size < min_n:
        return False
    mean = float(d.mean())
    if mean >= -tolerance:
        return False
    se = float(d.std(ddof=1)) / np.sqrt(d.size)
    return se == 0.0 or mean / se < -z


def decompose(risks: Mapping[tuple[str, str], float], tiers: Sequence[str], *,
              climatology: float, floor: float | None, tolerance: float = 1e-12,
              violation: Callable[[tuple[str, str]], bool] | None = None) -> list[AuditRow]:
    """``tolerance`` absorbs shortfalls that rare events missing from a finite sample can cause.
    ``violation``, when given, decides the floor check per (predictor, tier) instead of the
    plain comparison (used with :func:`significant_violation` on paired scores)."""
    rows: list[AuditRow] = []
    has_floor = floor is not None
    span = climatology - floor if has_floor else math.nan
    for tier in tiers:
        at_tier = {p: r for (p, t), r in risks.items() if t == tier}
        if not at_tier:
            continue
        best = min(at_tier.values())
        for predictor, risk in sorted(at_tier.items()):
            rows.append(AuditRow(
                predictor=predictor,
                tier=tier,
                risk=risk,
                telemetry_gap=best - floor if has_floor else math.nan,
                model_gap=risk - best,
                efficiency=(climatology - risk) / span if has_floor and span > 0 else math.nan,
                floor_violation=has_floor and (violation((predictor, tier)) if violation is not None
                                               else risk < floor - tolerance),
            ))
    return rows


def best_by_tier(risks: Mapping[tuple[str, str], float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for (_, tier), r in risks.items():
        out[tier] = min(r, out.get(tier, math.inf))
    return out


def information_yield(best: Mapping[str, float], tiers: Sequence[str], *,
                      volume_kb: Mapping[str, float]) -> list[tuple[str, float]]:
    """Loss removed by each tier over the previous one, per extra kilobyte of telemetry."""
    out = []
    for prev, cur in zip(tiers, tiers[1:]):
        if prev not in best or cur not in best:
            continue
        extra = volume_kb[cur] - volume_kb[prev]
        gain = best[prev] - best[cur]
        out.append((cur, gain / extra if extra > 0 else math.nan))
    return out
