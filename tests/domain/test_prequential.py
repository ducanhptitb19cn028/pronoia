"""Windowed prequential scores: the live audit's memory."""
import math

import pytest

from pronoia.domain.audit import decompose
from pronoia.domain.prequential import Ledger

TIERS = ["T0", "T2"]


def test_only_requests_admitted_in_the_window_count():
    led = Ledger(horizon_s=60.0)
    led.add("mode", 10.0, {("gbm", "T0"): 1.0}, climatology=2.0, floor=0.5)
    led.add("mode", 100.0, {("gbm", "T0"): 0.2}, climatology=1.0, floor=0.1)
    s = led.summary("mode", now=120.0, tiers=TIERS)
    assert s["requests"] == 1
    assert s["climatology"] == 1.0 and s["floor"] == 0.1


def test_summary_is_the_decomposition_of_the_window_means():
    led = Ledger(horizon_s=100.0)
    for t, (a, b) in enumerate([(0.5, 0.75), (0.25, 0.25)]):
        led.add("latency", float(t), {("gbm", "T0"): a, ("gbm", "T2"): b}, climatology=1.0, floor=0.1)
    s = led.summary("latency", now=5.0, tiers=TIERS)
    expected = decompose({("gbm", "T0"): 0.375, ("gbm", "T2"): 0.5}, TIERS, climatology=1.0, floor=0.1,
                         tolerance=1e-3)
    assert s["rows"] == [r.__dict__ for r in expected]


def test_predictors_missing_from_some_requests_are_left_out():
    led = Ledger(horizon_s=100.0)
    led.add("mode", 1.0, {("gbm", "T0"): 0.3, ("mlp", "T0"): 0.2}, climatology=1.0, floor=0.0)
    led.add("mode", 2.0, {("gbm", "T0"): 0.5}, climatology=1.0, floor=0.0)
    s = led.summary("mode", now=3.0, tiers=TIERS)
    assert {r["predictor"] for r in s["rows"]} == {"gbm"}


def test_floor_is_unknown_if_any_request_lacks_one():
    led = Ledger(horizon_s=100.0)
    led.add("mode", 1.0, {("gbm", "T0"): 0.3}, climatology=1.0, floor=0.1)
    led.add("mode", 2.0, {("gbm", "T0"): 0.3}, climatology=1.0, floor=None)
    s = led.summary("mode", now=3.0, tiers=TIERS)
    assert s["floor"] is None and math.isnan(s["rows"][0]["efficiency"])


def test_empty_window_has_no_summary():
    assert Ledger(horizon_s=10.0).summary("mode", now=3.0, tiers=TIERS) is None


def test_best_returns_the_lowest_risk_key():
    led = Ledger(horizon_s=100.0)
    led.add("mode", 1.0, {("gbm", "T0"): 0.3, ("resilience", "T2"): 0.1}, climatology=1.0, floor=0.0)
    assert led.best("mode", now=2.0) == ("resilience", "T2")
    assert led.best("latency", now=2.0) is None


def test_old_entries_are_dropped():
    led = Ledger(horizon_s=10.0)
    for t in range(100):
        led.add("mode", float(t), {("gbm", "T0"): 0.1}, climatology=1.0, floor=0.0)
    led.summary("mode", now=100.0, tiers=TIERS)
    assert len(led.entries["mode"]) <= 11


def test_chance_shortfalls_in_a_small_window_are_not_flagged():
    import numpy as np
    rng = np.random.default_rng(0)
    led = Ledger(horizon_s=1000.0)
    noise = rng.normal(0, 0.05, size=80)
    noise -= noise.mean()                                   # shortfall of exactly 0.004
    for t in range(80):
        f = 0.3 + rng.normal(0, 0.05)
        led.add("latency", float(t), {("gbm", "T0"): f - 0.004 + noise[t]}, climatology=0.5, floor=f)
    s = led.summary("latency", now=100.0, tiers=TIERS)
    assert s["rows"][0]["risk"] < s["floor"]
    assert not s["rows"][0]["floor_violation"]
    for t in range(80, 160):
        led.add("latency", float(t), {("gbm", "T0"): 0.1}, climatology=0.5, floor=0.3)
    s = led.summary("latency", now=200.0, tiers=TIERS)
    assert s["rows"][0]["floor_violation"]
