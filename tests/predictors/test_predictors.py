import numpy as np
import pytest

from pronoia.domain.behaviour import Mode
from pronoia.domain.resilience import FailureMode
from pronoia.domain.scoring import crps_quantiles
from pronoia.predictors.base import LEVELS
from pronoia.predictors.climatology import ClimatologyCategorical, ClimatologyLatency
from pronoia.predictors.gbm import GBMCategorical, GBMLatency
from pronoia.predictors.resilience_aware import ResilienceAwareMode

rng = np.random.default_rng(1)


def test_climatology_latency_returns_per_class_quantiles():
    y = np.r_[rng.normal(1, 0.1, 500), rng.normal(5, 0.1, 500)]
    groups = ["a"] * 500 + ["b"] * 500
    q = ClimatologyLatency().fit(np.zeros((1000, 0)), y, groups, []).predict_quantiles(np.zeros((2, 0)), ["a", "b"])
    assert q.shape == (2, len(LEVELS))
    assert q[0, 9] == pytest.approx(1.0, abs=0.05) and q[1, 9] == pytest.approx(5.0, abs=0.05)


def test_climatology_categorical_smooths_and_covers_all_labels():
    p = ClimatologyCategorical(alpha=0.5).fit(np.zeros((4, 0)), ["x", "x", "x", "y"], ["a"] * 4, [])
    [probs] = p.predict_proba(np.zeros((1, 0)), ["a"])
    assert probs["x"] == pytest.approx(3.5 / 5) and probs["y"] == pytest.approx(1.5 / 5)


def test_gbm_latency_uses_the_features():
    x = rng.uniform(0, 1, (3000, 1))
    y = 2 * x[:, 0] + rng.normal(0, 0.05, 3000)
    groups = ["a"] * 3000
    model = GBMLatency(levels=np.array([0.25, 0.5, 0.75]), max_iter=60).fit(x, y, groups, ["T0:x"])
    q = model.predict_quantiles(np.array([[0.2], [0.8]]), ["a", "a"])
    assert q[0, 1] == pytest.approx(0.4, abs=0.1) and q[1, 1] == pytest.approx(1.6, abs=0.1)
    clim = ClimatologyLatency(levels=np.array([0.25, 0.5, 0.75])).fit(x, y, groups, [])
    gq, cq = model.predict_quantiles(x[:200], groups[:200]), clim.predict_quantiles(x[:200], groups[:200])
    lv = np.array([0.25, 0.5, 0.75])
    assert np.mean([crps_quantiles(lv, gq[i], y[i]) for i in range(200)]) < \
        np.mean([crps_quantiles(lv, cq[i], y[i]) for i in range(200)])


def test_gbm_categorical_probabilities_sum_to_one():
    x = rng.uniform(0, 1, (1000, 1))
    y = np.where(x[:, 0] > 0.5, "degraded", "normal")
    [p_lo, p_hi] = GBMCategorical().fit(x, y, ["a"] * 1000, ["T0:x"]).predict_proba(np.array([[0.1], [0.9]]), ["a", "a"])
    assert sum(p_lo.values()) == pytest.approx(1.0)
    assert p_hi["degraded"] > 0.9 and p_lo["normal"] > 0.9


def test_gbm_categorical_handles_a_single_training_label():
    [p] = GBMCategorical().fit(np.zeros((5, 1)), ["normal"] * 5, ["a"] * 5, ["T0:x"]).predict_proba(np.zeros((1, 1)), ["a"])
    assert p == {"normal": 1.0}


def test_resilience_aware_mode_follows_the_replayed_breaker():
    cols = ["res:T2:permit", "res:T2:failure_rate", "res:T2:timeout_risk"]
    x_train = np.array([[1, 0.0, 0.0]] * 4)
    model = ResilienceAwareMode(FailureMode.FAIL_OPEN).fit(
        x_train, [Mode.NORMAL.value] * 4, ["POST /nl"] * 4, cols)
    rejected, closed = model.predict_proba(np.array([[0, 0.0, 0.0], [1, 0.6, 0.1]]), ["POST /nl"] * 2)
    assert rejected[Mode.DEGRADED.value] > 0.99
    assert closed[Mode.DEGRADED.value] == pytest.approx(0.6 + 0.4 * 0.1)


def test_resilience_aware_mode_falls_back_to_climatology_for_unguarded_classes():
    cols = ["res:T2:permit", "res:T2:failure_rate", "res:T2:timeout_risk"]
    x = np.array([[np.nan, np.nan, np.nan]] * 3)
    model = ResilienceAwareMode(FailureMode.FAIL_OPEN).fit(x, ["normal"] * 3, ["POST /orders"] * 3, cols)
    [p] = model.predict_proba(x[:1], ["POST /orders"])
    assert p["normal"] > 0.7
