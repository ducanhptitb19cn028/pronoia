"""The dashboard and the feeds behind it: timeline, info, and recorded runs replayed live."""
import time

from fastapi.testclient import TestClient

from pronoia.application.live import LiveConfig
from pronoia.infrastructure.api import create_app
from pronoia.infrastructure.otlp_json import traces_to_otlp
from pronoia.infrastructure.replay import ReplayFeeder, VirtualClock, create_replay_app
from pronoia.infrastructure.rundir import RecordedRun
from pronoia.simulate import AI_ROUTE, demo_spec, simulate_run

FAST = LiveConfig(refit_every_s=30.0, min_train=50, quantile_count=9, audit_window_s=120.0,
                  predictors=("climatology", "gbm", "resilience"), params={"gbm": {"max_iter": 20}})


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def recorded(n=300, start=1000.0):
    run = simulate_run(n, start_s=start, error_window=(60.0, 100.0))
    return RecordedRun("sim", run.traces, run.metrics, run.labels, run.ground_truth)


def test_root_redirects_to_the_dashboard_which_is_served_as_static_files():
    c = TestClient(create_app(demo_spec(), live=FAST))
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "ui/"
    page = c.get("/ui/")
    assert page.status_code == 200 and "Pronoia" in page.text and "app.js" in page.text
    js = c.get("/ui/app.js")
    assert js.status_code == 200 and c.get("/ui/style.css").status_code == 200
    assert js.headers["cache-control"] == "no-cache"       # an upgraded server never runs a stale page


def test_info_describes_the_deployment():
    info = TestClient(create_app(demo_spec(), live=FAST)).get("/v1/info").json()
    assert info["version"] and info["tiers"] == ["T0", "T2", "T3"]
    assert info["noise_declared"] and info["failure_mode"] == "fail_open"
    assert info["live"]["audit_window_s"] == 120.0 and "gbm" in info["live"]["predictors"]


def test_each_step_adds_a_point_to_the_timeline_and_the_snapshot_carries_predictions():
    rec = recorded()
    clock = Clock(1000.0)
    app = create_app(demo_spec(), clock=clock, decision_wait_s=2.0, live=FAST)
    c = TestClient(app)
    for k in range(3):
        part = rec.traces[k * 100:(k + 1) * 100]
        clock.t = max(t.end_s for t in part) + 3.0
        c.post("/v1/traces", json=traces_to_otlp(part))
        app.state.step()
    tl = c.get("/v1/audit/timeline").json()
    assert [p["t_s"] for p in tl] == sorted(p["t_s"] for p in tl) and len(tl) == 3
    assert "mode" in tl[-1]["targets"]
    snap = c.get("/v1/audit/live").json()
    assert AI_ROUTE in snap["predictions"] and snap["counts"][AI_ROUTE]
    since = c.get("/v1/audit/timeline", params={"since": tl[0]["t_s"]}).json()
    assert len(since) == 2


def test_a_hook_runs_before_every_step():
    calls = []
    app = create_app(demo_spec(), live=FAST, before_step=lambda: calls.append(1))
    app.state.step()
    app.state.step()
    assert calls == [1, 1]


def test_the_feeder_releases_telemetry_as_the_virtual_clock_passes_it():
    rec = recorded()
    clock = VirtualClock(rec.traces[0].root().start_s)
    app = create_app(demo_spec(), clock=clock, decision_wait_s=0.0, live=FAST)
    feeder = ReplayFeeder(app.state.store, rec, clock, step_s=30.0)
    feeder()
    now = clock()
    ended = {t.trace_id for t in rec.traces if t.end_s <= now}
    assert feeder.released_traces == len(ended) and 0 < len(ended) < len(rec.traces)
    assert set(app.state.store.labels) == {tid for tid in ended if tid in rec.labels}
    assert all(e[0] <= now for e in app.state.store.ground_truth)
    while not feeder.finished:
        feeder()
    assert feeder.released_traces == len(rec.traces)


def test_a_recorded_run_replays_live_into_the_dashboard():
    app = create_replay_app(demo_spec(), recorded(), live=FAST, speed=600.0, tick_s=0.05, decision_wait_s=2.0)
    with TestClient(app) as c:
        deadline = time.time() + 20.0
        while time.time() < deadline and not c.get("/v1/audit/live").json()["model_versions"]:
            time.sleep(0.1)
        snap = c.get("/v1/audit/live").json()
        assert snap["model_versions"] and snap["stats"]["rows"] > 50
        assert c.get("/v1/info").json()["mode"].startswith("replay")
