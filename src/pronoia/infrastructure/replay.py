"""Replay a recorded run through the live service on a virtual clock.

The feeder releases each trace when the virtual clock passes its end, with its outcome
label; metric samples and ground-truth events when the clock passes their timestamps. The
live analyser then sees exactly what it would have seen had the run been streamed to it,
only ``speed`` times faster, and the dashboard shows the run as it unfolded.
"""
from __future__ import annotations

import threading

from fastapi import FastAPI

from pronoia.application.live import LiveConfig
from pronoia.application.spec import AuditSpec
from pronoia.infrastructure.rundir import RecordedRun


class VirtualClock:
    def __init__(self, t_s: float):
        self.t = float(t_s)
        self.lock = threading.Lock()

    def __call__(self) -> float:
        return self.t

    def advance(self, dt_s: float) -> float:
        with self.lock:
            self.t += dt_s
            return self.t


class ReplayFeeder:
    def __init__(self, store, run: RecordedRun, clock: VirtualClock, *, step_s: float):
        self.store, self.clock, self.step_s = store, clock, step_s
        self.traces = sorted(run.traces, key=lambda t: t.end_s)
        self.metrics = sorted(run.metrics, key=lambda m: m.t_s)
        self.events = sorted(run.ground_truth.events, key=lambda e: e[0])
        self.labels = dict(run.labels)
        self.i = self.j = self.k = 0
        self.released_traces = 0

    @property
    def finished(self) -> bool:
        return self.i >= len(self.traces) and self.j >= len(self.metrics) and self.k >= len(self.events)

    def __call__(self) -> None:
        now = self.clock.advance(self.step_s)
        new = []
        while self.i < len(self.traces) and self.traces[self.i].end_s <= now:
            new.append(self.traces[self.i])
            self.i += 1
        if new:
            self.store.add_spans([s for t in new for s in t.spans])
            with self.store.lock:
                self.store.labels.update({t.trace_id: self.labels[t.trace_id] for t in new if t.trace_id in self.labels})
            self.released_traces += len(new)
        j0 = self.j
        while self.j < len(self.metrics) and self.metrics[self.j].t_s <= now:
            self.j += 1
        if self.j > j0:
            self.store.add_metrics(self.metrics[j0:self.j])
        k0 = self.k
        while self.k < len(self.events) and self.events[self.k][0] <= now:
            self.k += 1
        if self.k > k0:
            with self.store.lock:
                self.store.ground_truth.extend(self.events[k0:self.k])


def create_replay_app(spec: AuditSpec, run: RecordedRun, *, live: LiveConfig, speed: float = 10.0,
                      tick_s: float = 1.0, decision_wait_s: float = 10.0) -> FastAPI:
    from pronoia.infrastructure.api import create_app
    start = min(t.root().start_s for t in run.traces) if run.traces else 0.0
    clock = VirtualClock(start)
    holder: dict = {}
    app = create_app(spec, clock=clock, decision_wait_s=decision_wait_s, live=live, background=True,
                     tick_s=tick_s, before_step=lambda: holder["feed"](), mode=f"replay x{speed:g}: {run.name}")
    holder["feed"] = ReplayFeeder(app.state.store, run, clock, step_s=tick_s * speed)
    app.state.feeder = holder["feed"]
    return app
