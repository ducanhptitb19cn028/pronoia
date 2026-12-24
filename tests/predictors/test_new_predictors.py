"""Persistence, neural and resilience-aware latency predictors."""
import math

import numpy as np
import pytest

from pronoia.domain.scoring import crps_quantiles, log_loss_bits, quantile_levels
from pronoia.predictors.climatology import ClimatologyLatency
from pronoia.predictors.mlp import MLPCategorical, MLPLatency
from pronoia.predictors.persistence import PST_LEVELS, PersistenceCategorical, PersistenceLatency
from pronoia.predictors.resilience_aware import ResilienceAwareLatency

LEVELS = quantile_levels(9)


# -- persistence --------------------------------------------------------------------------
def _pst_columns():
    return ["pst:n"] + [f"pst:lat_q{j}" for j in range(1, len(PST_LEVELS) + 1)]


def test_persistence_returns_the_recent_quantiles_of_the_class():
    cols = _pst_columns()
    recent = np.linspace(1.0, 2.0, len(PST_LEVELS))
    X = np.array([[10.0, *recent]])
    model = PersistenceLatency(PST_LEVELS).fit(X, np.array([5.0]), ["g"], cols)
    assert np.allclose(model.predict_quantiles(X, ["g"])[0], recent)


def test_persistence_falls_back_to_climatology_without_recent_requests():
    cols = _pst_columns()
    Xtr = np.full((4, len(cols)), np.nan)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model = PersistenceLatency(LEVELS).fit(Xtr, y, ["g"] * 4, cols)
    clim = ClimatologyLatency(LEVELS).fit(Xtr, y, ["g"] * 4, cols)
    Xte = np.array([[1.0, *([0.5] * len(PST_LEVELS))]])    # one recent request is too few
    assert np.allclose(model.predict_quantiles(Xte, ["g"]), clim.predict_quantiles(Xte, ["g"]))


def test_persistence_categorical_smooths_recent_frequencies():
    cols = ["pst:n", "pst:mode=normal", "pst:mode=degraded"]
    Xtr = np.array([[np.nan, np.nan, np.nan]] * 2)
    model = PersistenceCategorical("pst:mode=", alpha=0.5).fit(Xtr, ["normal", "degraded"], ["g", "g"], cols)
    [p] = model.predict_proba(np.array([[8.0, 0.75, 0.25]]), ["g"])
    assert p["normal"] == pytest.approx((6 + 0.5) / (8 + 1.0))
    assert p["degraded"] == pytest.approx((2 + 0.5) / (8 + 1.0))


# -- neural rung --------------------------------------------------------------------------
def test_mlp_latency_learns_a_conditional_distribution():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(1500, 2))
    y = np.exp(1.0 + x[:, 0] + 0.1 * rng.normal(size=1500))
    groups = ["g"] * 1500
    tr, te = slice(0, 1200), slice(1200, None)
    mlp = MLPLatency(LEVELS, epochs=150, seed=0).fit(x[tr], y[tr], groups[tr], ["T0:a", "T0:b"])
    clim = ClimatologyLatency(LEVELS).fit(x[tr], y[tr], groups[tr], [])
    q_mlp = mlp.predict_quantiles(x[te], groups[te])
    q_clim = clim.predict_quantiles(x[te], groups[te])
    s_mlp = np.mean([crps_quantiles(LEVELS, q, v) for q, v in zip(q_mlp, y[te])])
    s_clim = np.mean([crps_quantiles(LEVELS, q, v) for q, v in zip(q_clim, y[te])])
    assert s_mlp < 0.5 * s_clim
    assert np.all(np.diff(q_mlp, axis=1) >= 0)


def test_mlp_latency_handles_missing_features():
    x = np.array([[np.nan, 1.0], [0.5, np.nan], [0.2, 0.3]] * 30)
    y = np.full(90, 2.0)
    q = MLPLatency(LEVELS, epochs=20).fit(x, y, ["g"] * 90, ["a", "b"]).predict_quantiles(x[:3], ["g"] * 3)
    assert np.all(np.isfinite(q))


def test_mlp_categorical_separates_classes():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(800, 1))
    y = ["degraded" if v > 0 else "normal" for v in x[:, 0]]
    model = MLPCategorical(epochs=150, seed=0).fit(x[:600], y[:600], ["g"] * 600, ["T0:a"])
    probs = model.predict_proba(x[600:], ["g"] * 200)
    assert np.mean([log_loss_bits(p, lab) for p, lab in zip(probs, y[600:])]) < 0.35


def test_mlp_categorical_with_one_label_is_certain():
    model = MLPCategorical().fit(np.zeros((5, 1)), ["normal"] * 5, ["g"] * 5, ["a"])
    assert model.predict_proba(np.zeros((1, 1)), ["g"]) == [{"normal": 1.0}]


# -- resilience-aware latency ------------------------------------------------------------
RCOLS = ["res:T2:permit", "res:T2:failure_rate", "res:T2:timeout_risk", "res:T2:call_median_s",
         "meta:entry", "meta:call_s", "meta:call_error", "meta:rest_s"]


def _training(rng, n=600):
    rows, y = [], []
    for i in range(n):
        rest = 0.3 + rng.uniform(0, 0.05)
        kind = i % 10
        if kind == 0:                                  # breaker open: no call, fast fallback
            rows.append([0.0, 0.5, 0.0, 2.0, 1.0, np.nan, np.nan, rest])
            y.append(rest)
        elif kind == 1:                                # failed call: fast error
            rows.append([1.0, 0.1, 0.0, 2.0, 1.0, 0.01, 1.0, rest])
            y.append(rest + 0.01)
        else:
            call = 2.0 * math.exp(0.3 * rng.normal())
            rows.append([1.0, 0.1, 0.0, 2.0, 1.0, call, 0.0, rest])
            y.append(rest + call)
    return np.array(rows), np.array(y)


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    X, y = _training(rng)
    return ResilienceAwareLatency(LEVELS, samples=4000, seed=0).fit(X, y, ["g"] * len(y), RCOLS)


def _row(permit, failure_rate, call_median):
    return np.array([[permit, failure_rate, 0.0, call_median, np.nan, np.nan, np.nan, np.nan]])


def test_open_breaker_predicts_the_fast_fallback(fitted):
    q = fitted.predict_quantiles(_row(0.0, 0.5, 2.0), ["g"])[0]
    assert q[len(q) // 2] == pytest.approx(0.325, abs=0.03)


def test_closed_breaker_predicts_the_call_plus_the_rest(fitted):
    q = fitted.predict_quantiles(_row(1.0, 0.0, 2.0), ["g"])[0]
    assert q[len(q) // 2] == pytest.approx(2.0 + 0.325, rel=0.08)


def test_failure_rate_mixes_in_fast_failures(fitted):
    calm = fitted.predict_quantiles(_row(1.0, 0.0, 2.0), ["g"])[0]
    stormy = fitted.predict_quantiles(_row(1.0, 0.6, 2.0), ["g"])[0]
    assert stormy[len(stormy) // 2] < calm[len(calm) // 2]


def test_slower_recent_calls_shift_the_prediction(fitted):
    base = fitted.predict_quantiles(_row(1.0, 0.0, 2.0), ["g"])[0]
    slow = fitted.predict_quantiles(_row(1.0, 0.0, 4.0), ["g"])[0]
    assert slow[len(slow) // 2] > 1.6 * base[len(base) // 2]


def test_realised_facts_are_never_read_at_prediction_time(fitted):
    row = _row(1.0, 0.1, 2.0)
    leaked = row.copy()
    leaked[0, 5:] = [9.0, 1.0, 9.0]
    assert np.allclose(fitted.predict_quantiles(row, ["g"]), fitted.predict_quantiles(leaked, ["g"]))


def test_unguarded_classes_get_climatology():
    X = np.full((50, len(RCOLS)), np.nan)
    X[:, 4] = 0.0
    y = np.linspace(0.1, 0.2, 50)
    model = ResilienceAwareLatency(LEVELS).fit(X, y, ["plain"] * 50, RCOLS)
    clim = ClimatologyLatency(LEVELS).fit(X, y, ["plain"] * 50, RCOLS)
    assert np.allclose(model.predict_quantiles(X[:1], ["plain"]), clim.predict_quantiles(X[:1], ["plain"]))


def test_mlp_latency_stays_near_the_range_it_was_trained_on():
    # Fitted on a few dozen requests with many features, then asked about inputs unlike them
    # (as early in a live run), the network must not extrapolate to absurd latencies.
    rng = np.random.default_rng(0)
    n, d = 60, 100
    X = rng.normal(size=(n, d))
    X[:, : d // 2] *= rng.exponential(50, size=d // 2)
    y = np.exp(rng.normal(-2.0, 0.5, n))
    m = MLPLatency(LEVELS).fit(X, y, ["a"] * n, None)
    q = m.predict_quantiles(rng.normal(size=(50, d)) * rng.exponential(200, size=d), ["a"] * 50)
    log_y = np.log(y)
    assert np.all(np.isfinite(q))
    assert q.max() <= np.exp(log_y.max() + 2 * log_y.std()) * (1 + 1e-9)
    assert q.min() >= np.exp(log_y.min() - 2 * log_y.std()) * (1 - 1e-9)
    assert np.all(np.diff(q, axis=1) >= 0)
