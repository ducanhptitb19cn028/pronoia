"""Ground truth known to the experimenter but never to a predictor (e.g. a fault schedule)."""
from __future__ import annotations

from bisect import bisect_right
from typing import Any, Iterable, Mapping


class Schedule:
    """Piecewise-constant settings: each event updates some keys from its time onwards."""

    def __init__(self, events: Iterable[tuple[float, Mapping[str, Any]]] = ()):
        self._events = sorted(((float(t), dict(v)) for t, v in events), key=lambda e: e[0])
        self._times = [t for t, _ in self._events]

    def at(self, t_s: float) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for _, update in self._events[: bisect_right(self._times, t_s)]:
            state.update(update)
        return state

    @property
    def events(self) -> list[tuple[float, dict[str, Any]]]:
        return [(t, dict(v)) for t, v in self._events]

    def __len__(self) -> int:
        return len(self._events)
