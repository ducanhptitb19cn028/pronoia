"""Replicate floor: identical probe requests under one configuration estimate the floor."""
import numpy as np
import pytest
from scipy.stats import norm

from pronoia.domain.replicate import replicate_floor, replicate_floor_categorical, replicate_floor_latency
from pronoia.domain.scoring import binary_entropy_bits, crps_quantiles, quantile_levels

LEVELS = quantile_levels(19)


def test_latency_estimate_matches_the_score_of_the_true_quantiles():
    rng = np.random.default_rng(0)
    y = rng.normal(size=600)
    truth = np.mean([crps_quantiles(LEVELS, norm.ppf(LEVELS), v) for v in rng.normal(size=20000)])
    assert replicate_floor_latency(y, LEVELS) == pytest.approx(truth, rel=0.05)


def test_categorical_estimate_is_the_entropy():
    rng = np.random.default_rng(1)
    labels = ["ok" if u > 0.3 else "fail" for u in rng.uniform(size=3000)]
    assert replicate_floor_categorical(labels) == pytest.approx(binary_entropy_bits(0.3), abs=0.02)


def test_a_constant_group_has_almost_no_floor():
    assert replicate_floor_categorical(["ok"] * 50) < 0.05


def test_groups_are_pooled_by_size_and_small_groups_are_skipped():
    rng = np.random.default_rng(2)
    groups = {"a": list(rng.normal(size=200)), "b": list(rng.normal(scale=2.0, size=100)), "tiny": [0.0, 1.0]}
    value, n = replicate_floor(groups, "latency", LEVELS, min_size=5)
    a = replicate_floor_latency(groups["a"], LEVELS)
    b = replicate_floor_latency(groups["b"], LEVELS)
    assert n == 300
    assert value == pytest.approx((200 * a + 100 * b) / 300)


def test_no_usable_group_gives_none():
    assert replicate_floor({"x": [1.0, 2.0]}, "latency", LEVELS, min_size=5) == (None, 0)
