import math

import pytest
from scipy.stats import norm

from pronoia.domain.behaviour import Mode
from pronoia.domain.noise import LognormalLatency
from pronoia.domain.resilience import FailureMode
from pronoia.domain.oracle import latency_floor_crps, mode_oracle
from pronoia.domain.scoring import crps_lognormal

LAT = LognormalLatency(median_s=0.8, sigma=0.6, per_output_token_s=0.025)


def test_exceedance_uses_the_shifted_lognormal():
    expected = 1 - norm.cdf((math.log(3.0 - 1.6) - math.log(0.8)) / 0.6)
    assert LAT.exceedance(3.0, output_tokens=64) == pytest.approx(expected)


def test_exceedance_is_certain_when_the_threshold_is_below_the_shift():
    assert LAT.exceedance(1.0, output_tokens=64) == 1.0


def test_latency_floor_scores_the_realised_draw_of_the_known_distribution():
    # realised AI span 2.4 s = draw + 64 tokens * 25 ms + 0.2 s injected delay
    got = latency_floor_crps(LAT, ai_durations_s=[2.4], output_tokens=[64], extra_s=0.2)
    assert got == pytest.approx(crps_lognormal(math.log(0.8), 0.6, 2.4 - 1.6 - 0.2))


def test_latency_floor_is_zero_without_an_ai_call():
    assert latency_floor_crps(LAT, ai_durations_s=[], output_tokens=[], extra_s=0.0) == 0.0


def test_latency_floor_with_several_ai_calls_is_positive_and_finite():
    got = latency_floor_crps(LAT, ai_durations_s=[2.0, 2.5], output_tokens=[64, 64], extra_s=0.0)
    assert 0.0 < got < 2.0


def test_mode_is_certain_when_the_breaker_rejects_the_call():
    dist = mode_oracle(LAT, permitted=False, error_rate=0.0, timeout_s=10.0, upstream_s=0.3,
                       output_tokens=64, extra_s=0.0, failure_mode=FailureMode.FAIL_OPEN)
    assert dist == {Mode.DEGRADED: 1.0}


def test_mode_probability_when_the_call_is_permitted():
    dist = mode_oracle(LAT, permitted=True, error_rate=0.6, timeout_s=3.3, upstream_s=0.3,
                       output_tokens=64, extra_s=0.0, failure_mode=FailureMode.FAIL_CLOSED)
    q = 0.6 + 0.4 * LAT.exceedance(3.0, output_tokens=64)
    assert dist[Mode.REJECTED] == pytest.approx(q)
    assert dist[Mode.NORMAL] == pytest.approx(1 - q)


def test_oracle_quantiles_of_one_draw_are_the_lognormal_quantiles():
    import numpy as np
    from pronoia.domain.oracle import oracle_draw_quantiles
    levels = np.array([0.1, 0.5, 0.9])
    q = oracle_draw_quantiles(LAT, k=1, levels=levels)
    assert q == pytest.approx(np.exp(LAT.mu + LAT.sigma * norm.ppf(levels)))


def test_oracle_quantiles_of_two_draws_exceed_those_of_one():
    import numpy as np
    from pronoia.domain.oracle import oracle_draw_quantiles
    levels = np.array([0.5])
    assert oracle_draw_quantiles(LAT, k=2, levels=levels)[0] > oracle_draw_quantiles(LAT, k=1, levels=levels)[0]
