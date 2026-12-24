"""Report output: strict JSON (NaN and infinities become null) and a readable summary table."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _fmt(v, digits=4) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def summary_table(report: dict) -> str:
    """One block per target: floor, climatology and every (predictor, tier) row."""
    out = []
    for target, s in report.get("targets", {}).items():
        unit = "CRPS (s)" if target == "latency" else "bits"
        rep = s.get("replicate_floor") or {}
        out.append(f"\n{target}  [{unit}]  requests={s['evaluated_requests']}  floor={_fmt(s['floor'])}"
                   f"  replicate floor={_fmt(rep.get('value'))}  climatology={_fmt(s['climatology'])}")
        out.append(f"  {'predictor':<12}{'tier':<6}{'risk':>9}{'eta':>8}{'tel.gap':>9}{'mod.gap':>9}  alarm")
        for r in s["rows"]:
            out.append(f"  {r['predictor']:<12}{r['tier']:<6}{_fmt(r['risk']):>9}{_fmt(r['efficiency'], 3):>8}"
                       f"{_fmt(r['telemetry_gap']):>9}{_fmt(r['model_gap']):>9}  {'FLOOR' if r['floor_violation'] else ''}")
        yields = s.get("information_yield") or {}
        if yields:
            out.append("  yield per kB: " + ", ".join(f"{t}={_fmt(v)}" for t, v in yields.items()))
    return "\n".join(out) + "\n"
