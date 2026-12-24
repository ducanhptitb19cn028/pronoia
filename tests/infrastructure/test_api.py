from fastapi.testclient import TestClient

from pronoia.application.spec import AuditSpec
from pronoia.domain.behaviour import BehaviourExtractor, ClassKey, default_mode_rules
from pronoia.domain.tiers import FeatureExtractor, TierSpec
from pronoia.infrastructure.api import create_app
from tests.infrastructure.test_otlp_json import TRACE_HEX, otlp_payload


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def client(clock):
    spec = AuditSpec(extractor=BehaviourExtractor(ClassKey(), default_mode_rules()),
                     features=FeatureExtractor((TierSpec("T0"),), window_s=30.0))
    return TestClient(create_app(spec, clock=clock, decision_wait_s=2.0))


def test_health():
    assert client(Clock()).get("/healthz").json() == {"status": "ok"}


def test_ingested_trace_becomes_a_behaviour_after_the_decision_wait():
    clock = Clock(10.0)
    c = client(clock)
    assert c.post("/v1/traces", json=otlp_payload()).status_code == 200
    assert c.get("/v1/behaviours").json() == []
    clock.t = 13.0
    [b] = c.get("/v1/behaviours").json()
    assert b["trace_id"] == TRACE_HEX and b["mode"] == "rejected"


def test_labels_attach_outcomes():
    clock = Clock(10.0)
    c = client(clock)
    c.post("/v1/traces", json=otlp_payload())
    assert c.post("/v1/labels", json=[{"trace_id": TRACE_HEX, "outcome": False}]).status_code == 200
    clock.t = 13.0
    [b] = c.get("/v1/behaviours").json()
    assert b["outcome"] is False


def test_protobuf_is_refused_clearly_without_the_optional_dependency_and_malformed_bodies_are_400():
    from pronoia.infrastructure.api import HAVE_PROTO
    c = client(Clock())
    r = c.post("/v1/traces", content=b"\xff\xff\xff", headers={"content-type": "application/x-protobuf"})
    assert r.status_code == (400 if HAVE_PROTO else 415)
    assert c.post("/v1/traces", content=b"{not json", headers={"content-type": "application/json"}).status_code == 400


# -- live analysis over HTTP -------------------------------------------------------------
import time

from pronoia.application.live import LiveConfig
from pronoia.infrastructure.otlp_json import traces_to_otlp
from pronoia.simulate import AI_ROUTE, demo_spec, simulate_run

FAST = LiveConfig(refit_every_s=30.0, min_train=50, quantile_count=9, audit_window_s=120.0,
                  predictors=("climatology", "gbm", "resilience"), params={"gbm": {"max_iter": 20}})


def live_client(clock, **kw):
    app = create_app(demo_spec(), clock=clock, decision_wait_s=2.0, live=FAST, **kw)
    return app, TestClient(app)


def test_metrics_endpoint_serves_prometheus_text():
    _, c = live_client(Clock(0.0))
    r = c.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "# TYPE pronoia_requests_total counter" in r.text


def test_predict_is_refused_until_a_model_exists():
    _, c = live_client(Clock(0.0))
    assert c.get("/v1/predict", params={"request_class": AI_ROUTE}).status_code == 409


def test_streamed_traces_become_a_live_audit_and_predictions():
    run = simulate_run(300, start_s=1000.0, error_window=(100.0, 160.0))
    clock = Clock(1000.0)
    app, c = live_client(clock)
    c.post("/v1/ground-truth", json=[{"t_s": t, "values": v} for t, v in run.ground_truth.events])
    for k in range(4):
        part = run.traces[k * 75:(k + 1) * 75]
        clock.t = max(t.end_s for t in part)
        assert c.post("/v1/traces", json=traces_to_otlp(part)).status_code == 200
        c.post("/v1/labels", json=[{"trace_id": t.trace_id, "outcome": run.labels[t.trace_id]} for t in part])
        clock.t += 3.0
        app.state.step()
    snap = c.get("/v1/audit/live").json()
    assert snap["stats"]["rows"] == 300 and snap["model_versions"]
    assert snap["targets"]["mode"]["floor"] is not None
    p = c.get("/v1/predict", params={"request_class": AI_ROUTE})
    assert p.status_code == 200 and len(p.json()["latency"]["quantiles"]) == 9
    assert "pronoia_predicted_mode_probability" in c.get("/metrics").text


def test_telemetry_older_than_the_context_is_evicted():
    clock = Clock(10.0)
    app, c = live_client(clock)
    c.post("/v1/traces", json=otlp_payload())
    clock.t = 10_000.0
    app.state.step()
    assert app.state.store.final_traces() == []


def test_background_loop_steps_on_its_own():
    run = simulate_run(60, start_s=time.time() - 100.0)
    app = create_app(demo_spec(), decision_wait_s=0.05, live=FAST, background=True, tick_s=0.05)
    with TestClient(app) as c:
        c.post("/v1/traces", json=traces_to_otlp(run.traces))
        deadline = time.time() + 5.0
        while time.time() < deadline and c.get("/v1/audit/live").json()["stats"]["rows"] < 60:
            time.sleep(0.05)
        assert c.get("/v1/audit/live").json()["stats"]["rows"] == 60


def test_otlp_protobuf_ingest():
    pytest = __import__("pytest")
    pb = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
    from opentelemetry.proto.trace.v1.trace_pb2 import Span as PbSpan, Status
    run = simulate_run(5)
    req = pb.ExportTraceServiceRequest()
    for tr in run.traces:
        for s in tr.spans:
            rs = req.resource_spans.add()
            rs.resource.attributes.append(KeyValue(key="service.name", value=AnyValue(string_value=s.service)))
            sp = rs.scope_spans.add().spans.add()
            sp.trace_id, sp.span_id = bytes.fromhex(s.trace_id), bytes.fromhex(s.span_id)
            if s.parent_span_id:
                sp.parent_span_id = bytes.fromhex(s.parent_span_id)
            sp.name, sp.kind = s.name, {"server": PbSpan.SPAN_KIND_SERVER, "client": PbSpan.SPAN_KIND_CLIENT}[s.kind.value]
            sp.start_time_unix_nano, sp.end_time_unix_nano = s.start_ns, s.end_ns
            if s.status_error:
                sp.status.code = Status.STATUS_CODE_ERROR
            for k, v in s.attributes.items():
                val = (AnyValue(bool_value=v) if isinstance(v, bool) else AnyValue(int_value=v) if isinstance(v, int)
                       else AnyValue(string_value=str(v)))
                sp.attributes.append(KeyValue(key=k, value=val))
    clock = Clock(10.0)
    app, c = live_client(clock)
    r = c.post("/v1/traces", content=req.SerializeToString(), headers={"content-type": "application/x-protobuf"})
    assert r.status_code == 200
    clock.t = 20.0
    got = {t.trace_id: t for t in app.state.store.final_traces()}
    assert set(got) == {t.trace_id for t in run.traces}
    for t in run.traces:
        assert sorted(got[t.trace_id].spans, key=lambda s: s.span_id) == sorted(t.spans, key=lambda s: s.span_id)
