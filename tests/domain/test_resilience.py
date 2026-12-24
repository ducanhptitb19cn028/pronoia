import pytest

from pronoia.domain.resilience import BreakerConfig, BreakerState, CircuitBreaker

CFG = BreakerConfig(window_size=20, failure_rate_threshold=50.0, minimum_calls=20,
                    open_duration_s=10.0, half_open_calls=5)


def feed(cb, outcomes, t0=0.0, dt=0.1):
    t = t0
    for ok in outcomes:
        assert cb.try_acquire(t)
        cb.record(ok, t)
        t += dt
    return t


def test_stays_closed_below_the_minimum_number_of_calls():
    cb = CircuitBreaker(CFG)
    feed(cb, [False] * 19)
    assert cb.state(2.0) is BreakerState.CLOSED


def test_opens_when_the_failure_rate_reaches_the_threshold():
    cb = CircuitBreaker(CFG)
    feed(cb, [False, True] * 10)          # 50% of 20
    assert cb.state(2.0) is BreakerState.OPEN


def test_stays_closed_just_below_the_threshold():
    cb = CircuitBreaker(CFG)
    feed(cb, [False] * 9 + [True] * 11)
    assert cb.state(2.0) is BreakerState.CLOSED


def test_window_is_count_based_and_forgets_old_calls():
    cb = CircuitBreaker(CFG)
    feed(cb, [True] * 20 + [False] * 9)   # window now: 11 successes, 9 failures
    assert cb.state(5.0) is BreakerState.CLOSED


def test_open_rejects_until_the_open_duration_has_elapsed():
    cb = CircuitBreaker(CFG)
    t_open = feed(cb, [False] * 20) - 0.1
    assert not cb.try_acquire(t_open + 5.0)
    assert not cb.would_permit(t_open + 9.9)
    assert cb.would_permit(t_open + 10.0)


def test_half_open_permits_a_fixed_number_of_calls():
    cb = CircuitBreaker(CFG)
    t_open = feed(cb, [False] * 20) - 0.1
    t = t_open + 10.0
    assert [cb.try_acquire(t) for _ in range(6)] == [True] * 5 + [False]
    assert cb.state(t) is BreakerState.HALF_OPEN


@pytest.mark.parametrize("results,expected", [
    ([False, False, False, True, True], BreakerState.OPEN),     # 60% failed
    ([False, False, True, True, True], BreakerState.CLOSED),    # 40% failed
])
def test_half_open_trial_decides_the_next_state(results, expected):
    cb = CircuitBreaker(CFG)
    t_open = feed(cb, [False] * 20) - 0.1
    t = t_open + 10.0
    for ok in results:
        assert cb.try_acquire(t)
    for ok in results:
        cb.record(ok, t)
    assert cb.state(t) is expected


def test_closing_resets_the_window():
    cb = CircuitBreaker(CFG)
    t_open = feed(cb, [False] * 20) - 0.1
    t = t_open + 10.0
    for _ in range(5):
        cb.try_acquire(t)
    for _ in range(5):
        cb.record(True, t)
    feed(cb, [False] * 19, t0=t)
    assert cb.state(t + 3.0) is BreakerState.CLOSED


def test_count_based_minimum_is_capped_by_the_window_size():
    assert BreakerConfig(window_size=20, minimum_calls=100).effective_minimum_calls == 20
    assert BreakerConfig(window_size=20, minimum_calls=10).effective_minimum_calls == 10
