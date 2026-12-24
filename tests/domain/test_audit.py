import pytest

from pronoia.domain.audit import decompose, information_yield

RISKS = {("gbm", "T0"): 0.80, ("nn", "T0"): 0.75, ("gbm", "T3"): 0.42, ("nn", "T3"): 0.44}


def rows_by_key(rows):
    return {(r.predictor, r.tier): r for r in rows}


def test_best_predictor_per_tier_defines_the_telemetry_gap():
    rows = rows_by_key(decompose(RISKS, ["T0", "T3"], climatology=1.0, floor=0.4))
    assert rows[("nn", "T0")].telemetry_gap == pytest.approx(0.35)
    assert rows[("gbm", "T3")].telemetry_gap == pytest.approx(0.02)


def test_model_gap_is_the_distance_to_the_best_predictor_of_the_tier():
    rows = rows_by_key(decompose(RISKS, ["T0", "T3"], climatology=1.0, floor=0.4))
    assert rows[("gbm", "T0")].model_gap == pytest.approx(0.05)
    assert rows[("nn", "T0")].model_gap == pytest.approx(0.0)


def test_efficiency_runs_from_climatology_to_the_floor():
    rows = rows_by_key(decompose(RISKS, ["T0", "T3"], climatology=1.0, floor=0.4))
    assert rows[("gbm", "T3")].efficiency == pytest.approx((1.0 - 0.42) / 0.6)


def test_a_risk_below_the_floor_is_flagged():
    rows = decompose({("gbm", "T0"): 0.3}, ["T0"], climatology=1.0, floor=0.4)
    assert rows[0].floor_violation


def test_information_yield_is_loss_removed_per_kilobyte():
    best = {"T0": 0.75, "T3": 0.42}
    got = dict(information_yield(best, ["T0", "T3"], volume_kb={"T0": 0.20, "T3": 0.25}))
    assert got["T3"] == pytest.approx(0.33 / 0.05)
    assert "T0" not in got


def test_without_a_floor_only_model_gaps_are_reported():
    import math
    rows = decompose(RISKS, ["T0"], climatology=1.0, floor=None)
    assert all(math.isnan(r.telemetry_gap) and math.isnan(r.efficiency) for r in rows)
    assert sorted(r.model_gap for r in rows) == pytest.approx([0.0, 0.05])


def test_small_shortfalls_within_tolerance_are_not_violations():
    rows = decompose({("gbm", "T0"): 0.3995}, ["T0"], climatology=1.0, floor=0.4, tolerance=1e-3)
    assert not rows[0].floor_violation


def test_violation_needs_a_significant_paired_shortfall():
    from pronoia.domain.audit import significant_violation
    rng = __import__("numpy").random.default_rng(0)
    noise = rng.normal(0.0, 0.05, size=90) - 0.004          # small shortfall, within noise
    assert not significant_violation(noise, tolerance=1e-3)
    assert significant_violation(noise - 0.05, tolerance=1e-3)    # systematic: leakage
    assert not significant_violation([], tolerance=1e-3)
    assert not significant_violation([-0.5] * 10, tolerance=1e-3)   # too few requests to judge
