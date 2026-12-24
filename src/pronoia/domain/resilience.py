"""Declared resilience behaviour, compiled into an executable model.

A circuit breaker is not random: given its configuration and the outcomes of the calls it
has seen, its state is determined. ``CircuitBreaker`` reproduces the count-based semantics
of Resilience4j so that the breaker state can be replayed from telemetry instead of learned.

Semantics reproduced (Resilience4j 2.x, COUNT_BASED window):
* CLOSED records outcomes in a ring of ``window_size``; once at least the effective minimum
  number of calls is recorded and the failure rate is >= the threshold, it opens.
* OPEN rejects calls; the first call after ``open_duration_s`` moves it to HALF_OPEN.
* HALF_OPEN permits ``half_open_calls`` calls; when all have completed, it opens again if
  their failure rate is >= the threshold, and otherwise closes with an empty window.
Slow-call thresholds are not modelled (their Resilience4j defaults never trigger here).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

from pronoia.domain.behaviour import Mode


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class FailureMode(str, Enum):
    FAIL_OPEN = "fail_open"       # degraded answer, success status
    FAIL_CLOSED = "fail_closed"   # error surfaced to the caller

    @property
    def failure_label(self) -> Mode:
        return Mode.DEGRADED if self is FailureMode.FAIL_OPEN else Mode.REJECTED


@dataclass(frozen=True)
class BreakerConfig:
    # Defaults are Resilience4j's own, so an undeclared field behaves as in the library.
    window_size: int = 100
    failure_rate_threshold: float = 50.0      # percent
    minimum_calls: int = 100
    open_duration_s: float = 60.0
    half_open_calls: int = 10

    @property
    def effective_minimum_calls(self) -> int:
        return min(self.minimum_calls, self.window_size)


class CircuitBreaker:
    def __init__(self, config: BreakerConfig):
        self.config = config
        self._state = BreakerState.CLOSED
        self._window: deque[bool] = deque(maxlen=config.window_size)
        self._opened_at = 0.0
        self._half_open_permits = 0
        self._half_open_results: list[bool] = []

    # -- queries ------------------------------------------------------------------------
    def state(self, at_s: float) -> BreakerState:
        """The state the breaker reports at ``at_s`` (transitions out of OPEN are lazy)."""
        return self._state

    def would_permit(self, at_s: float) -> bool:
        if self._state is BreakerState.CLOSED:
            return True
        if self._state is BreakerState.OPEN:
            return at_s - self._opened_at >= self.config.open_duration_s
        return self._half_open_permits < self.config.half_open_calls

    def open_remaining_s(self, at_s: float) -> float:
        if self._state is not BreakerState.OPEN:
            return 0.0
        return max(0.0, self.config.open_duration_s - (at_s - self._opened_at))

    def failure_rate(self) -> float:
        return 0.0 if not self._window else 100.0 * self._window.count(False) / len(self._window)

    # -- commands -----------------------------------------------------------------------
    def try_acquire(self, at_s: float) -> bool:
        if self._state is BreakerState.OPEN:
            if at_s - self._opened_at < self.config.open_duration_s:
                return False
            self._to_half_open()
        if self._state is BreakerState.HALF_OPEN:
            if self._half_open_permits >= self.config.half_open_calls:
                return False
            self._half_open_permits += 1
        return True

    def record(self, success: bool, at_s: float) -> None:
        if self._state is BreakerState.CLOSED:
            self._window.append(success)
            if (len(self._window) >= self.config.effective_minimum_calls
                    and self.failure_rate() >= self.config.failure_rate_threshold):
                self._to_open(at_s)
        elif self._state is BreakerState.HALF_OPEN:
            self._half_open_results.append(success)
            if len(self._half_open_results) >= self.config.half_open_calls:
                failed = self._half_open_results.count(False)
                rate = 100.0 * failed / len(self._half_open_results)
                if rate >= self.config.failure_rate_threshold:
                    self._to_open(at_s)
                else:
                    self._to_closed()
        # results arriving while OPEN (calls admitted before it opened) are ignored

    # -- transitions --------------------------------------------------------------------
    def _to_open(self, at_s: float) -> None:
        self._state, self._opened_at = BreakerState.OPEN, at_s
        self._window.clear()

    def _to_half_open(self) -> None:
        self._state = BreakerState.HALF_OPEN
        self._half_open_permits, self._half_open_results = 0, []

    def _to_closed(self) -> None:
        self._state = BreakerState.CLOSED
        self._window.clear()
