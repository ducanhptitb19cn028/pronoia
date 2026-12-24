import math

import numpy as np
import pytest
from scipy.stats import norm

from pronoia.domain.scoring import (binary_entropy_bits, crps_lognormal, crps_quantiles,
                                    crps_samples, log_loss_bits, quantile_levels)


def normal_crps(y, mu=0.0, s=1.0):
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))


def test_crps_of_a_point_forecast_is_the_absolute_error():
    assert crps_samples(np.array([2.0]), 5.0) == pytest.approx(3.0)


def test_crps_from_samples_converges_to_the_closed_form_normal():
    grid = norm.ppf((np.arange(20001) + 0.5) / 20001)
    assert crps_samples(grid, 0.0) == pytest.approx(normal_crps(0.0), abs=1e-3)


@pytest.mark.parametrize("y", [0.3, 0.8, 2.5, 6.0])
def test_closed_form_lognormal_crps_matches_samples(y):
    mu, sigma = math.log(0.8), 0.6
    grid = np.exp(mu + sigma * norm.ppf((np.arange(200001) + 0.5) / 200001))
    assert crps_lognormal(mu, sigma, y) == pytest.approx(crps_samples(grid, y), rel=5e-3)


def test_shifted_lognormal_crps_handles_observations_below_the_shift():
    mu, sigma, shift = math.log(0.8), 0.6, 1.6
    grid = shift + np.exp(mu + sigma * norm.ppf((np.arange(200001) + 0.5) / 200001))
    assert crps_lognormal(mu, sigma, 1.2, shift=shift) == pytest.approx(crps_samples(grid, 1.2), rel=5e-3)


def test_quantile_crps_approximates_the_continuous_score():
    levels = quantile_levels(99)
    assert crps_quantiles(levels, norm.ppf(levels), 0.3) == pytest.approx(normal_crps(0.3), rel=0.03)


def test_quantile_levels_are_equally_spaced_inside_the_unit_interval():
    assert quantile_levels(19)[0] == pytest.approx(0.05)
    assert quantile_levels(19)[-1] == pytest.approx(0.95)


def test_log_loss_is_in_bits_and_clipped():
    assert log_loss_bits({"a": 0.5, "b": 0.5}, "a") == pytest.approx(1.0)
    assert log_loss_bits({"a": 1.0}, "a") == pytest.approx(0.0)
    assert log_loss_bits({"a": 1.0}, "b", eps=1e-6) == pytest.approx(-math.log2(1e-6))


@pytest.mark.parametrize("q,h", [(0.5, 1.0), (0.0, 0.0), (1.0, 0.0)])
def test_binary_entropy(q, h):
    assert binary_entropy_bits(q) == pytest.approx(h)
