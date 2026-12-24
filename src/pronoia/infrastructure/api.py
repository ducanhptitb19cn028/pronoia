"""HTTP service: an OTLP/HTTP endpoint that any OpenTelemetry Collector can export to.

Add one ``otlphttp`` exporter pointing at this service to the Collector's traces and metrics
pipelines; nothing in the observed application changes. Labels (outcomes) and ground truth
(e.g. a fault schedule) arrive on their own endpoints and are never shown to predictors.

With live analysis on, a loop steps the live analyser every ``tick_s`` seconds. Results leave
through ``GET /v1/predict`` (the predictive distribution for a request admitted now),
``GET /v1/audit/live`` (the windowed audit) and ``GET /metrics`` (Prometheus text format).
"""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pronoia
from pronoia.application.live import LiveAnalyzer, LiveConfig, NotReady

from pronoia.application.dataset import build_dataset
from pronoia.application.run_audit import run_audit
from pronoia.application.spec import AuditSpec
from pronoia.domain.ground_truth import Schedule
from pronoia.domain.telemetry import MetricSample, Span, Trace
from pronoia.infrastructure.otlp_json import parse_otlp_metrics, parse_otlp_traces
from pronoia.infrastructure.report import json_safe

try:  # optional: OTLP/HTTP protobuf
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    HAVE_PROTO = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_PROTO = False


class TelemetryStore:
    """Bounded in-memory store. A trace is final once its root has arrived and no span has
    arrived for ``decision_wait_s`` (the same rule as the Collector's tail-sampling processor)."""

    def __init__(self, clock: Callable[[], float], decision_wait_s: float, max_traces: int = 200_000,
                 max_metrics: int = 2_000_000):
        self.clock, self.wait = clock, decision_wait_s
        self.max_traces, self.max_metrics = max_traces, max_metrics
        self._spans: OrderedDict[str, list[Span]] = OrderedDict()
        self._touched: dict[str, float] = {}
        self.metrics: list[MetricSample] = []
        self.labels: dict[str, bool] = {}
        self.ground_truth: list[tuple[float, dict]] = []
        self.ingested_bytes = {"traces": 0, "metrics": 0}
        self.lock = threading.Lock()

    def add_spans(self, spans: list[Span]) -> None:
        now = self.clock()
        with self.lock:
            for s in spans:
                self._spans.setdefault(s.trace_id, []).append(s)
                self._touched[s.trace_id] = now
            while len(self._spans) > self.max_traces:
                tid, _ = self._spans.popitem(last=False)
                self._touched.pop(tid, None)

    def add_metrics(self, samples: list[MetricSample]) -> None:
        with self.lock:
            self.metrics.extend(samples)
            if len(self.metrics) > self.max_metrics:
                del self.metrics[: len(self.metrics) - self.max_metrics]

    def evict(self, before: float) -> None:
        """Forget traces last touched before ``before`` and metric samples taken before it."""
        with self.lock:
            old = [tid for tid, t in self._touched.items() if t < before]
            for tid in old:
                self._spans.pop(tid, None)
                self._touched.pop(tid, None)
            self.metrics = [m for m in self.metrics if m.t_s >= before]
            self.ground_truth = [e for e in self.ground_truth if e[0] >= before] or self.ground_truth[-1:]

    def final_traces(self) -> list[Trace]:
        now = self.clock()
        out = []
        with self.lock:
            for tid, spans in self._spans.items():
                if now - self._touched[tid] < self.wait:
                    continue
                trace = Trace(tid, tuple(sorted(spans, key=lambda s: s.start_ns)))
                try:
                    trace.root()
                except ValueError:
                    continue
                out.append(trace)
        return out


class Label(BaseModel):
    trace_id: str
    outcome: bool


class GroundTruthEvent(BaseModel):
    t_s: float
    values: dict


log = logging.getLogger("pronoia")


UI_DIR = Path(__file__).resolve().parents[1] / "ui"


def create_app(spec: AuditSpec, *, clock: Callable[[], float] = time.time, decision_wait_s: float = 10.0,
               live: LiveConfig | None = LiveConfig(), background: bool = False, tick_s: float = 5.0,
               before_step: Callable[[], None] | None = None, mode: str = "live",
               timeline_points: int = 720) -> FastAPI:
    """``before_step`` runs before every step (a replay feeds recorded telemetry there);
    ``mode`` is what the dashboard shows the deployment as."""
    store = TelemetryStore(clock, decision_wait_s)
    analyzer = LiveAnalyzer(spec, live) if live is not None else None
    timeline: deque = deque(maxlen=timeline_points)
    stop = threading.Event()

    def step() -> None:
        """One live step: analyse newly final traces, then forget telemetry beyond the context."""
        if before_step is not None:
            before_step()
        if analyzer is None:
            return
        now = clock()
        with store.lock:
            metrics = list(store.metrics)
            labels = dict(store.labels)
            schedule = Schedule(store.ground_truth)
        analyzer.step(now, traces=store.final_traces(), metrics=metrics, labels=labels, ground_truth=schedule)
        snap = analyzer.snapshot(now)
        timeline.append({"t_s": now, "targets": snap["targets"], "stats": snap["stats"],
                         "model_versions": len(snap["model_versions"])})
        store.evict(now - live.context_s)

    def loop() -> None:
        while not stop.wait(tick_s):
            try:
                step()
            except Exception:          # the loop must survive a bad batch; the next tick retries
                log.exception("live step failed")

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        worker = None
        if background and analyzer is not None:
            worker = threading.Thread(target=loop, name="pronoia-live", daemon=True)
            worker.start()
        yield
        stop.set()
        if worker is not None:
            worker.join(timeout=5.0)

    app = FastAPI(title="Pronoia", version=pronoia.__version__, lifespan=lifespan)
    app.state.store, app.state.live, app.state.step = store, analyzer, step

    async def _payload(request: Request, proto_type):
        body = await request.body()
        ctype = request.headers.get("content-type", "application/json").split(";")[0].strip()
        if ctype == "application/x-protobuf":
            if not HAVE_PROTO:
                raise HTTPException(415, "protobuf ingest needs the 'otlp-proto' extra; send OTLP/JSON instead")
            msg = proto_type()
            try:
                msg.ParseFromString(body)
            except Exception as e:          # google.protobuf.message.DecodeError
                raise HTTPException(400, f"malformed OTLP protobuf: {e}")
            return MessageToDict(msg), len(body)
        import json
        try:
            return json.loads(body or b"{}"), len(body)
        except ValueError as e:
            raise HTTPException(400, f"malformed JSON: {e}")

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.post("/v1/traces")
    async def traces(request: Request):
        payload, size = await _payload(request, ExportTraceServiceRequest if HAVE_PROTO else None)
        store.add_spans(parse_otlp_traces(payload))
        store.ingested_bytes["traces"] += size
        return {}

    @app.post("/v1/metrics")
    async def metrics(request: Request):
        payload, size = await _payload(request, ExportMetricsServiceRequest if HAVE_PROTO else None)
        store.add_metrics(parse_otlp_metrics(payload))
        store.ingested_bytes["metrics"] += size
        return {}

    @app.post("/v1/labels")
    def labels(items: list[Label]):
        with store.lock:
            store.labels.update({i.trace_id: i.outcome for i in items})
        return {"accepted": len(items)}

    @app.post("/v1/ground-truth")
    def ground_truth(items: list[GroundTruthEvent]):
        with store.lock:
            store.ground_truth.extend((i.t_s, i.values) for i in items)
        return {"accepted": len(items)}

    @app.get("/v1/behaviours")
    def behaviours(limit: int = 1000):
        out = []
        for tr in store.final_traces()[-limit:]:
            b = spec.extractor.extract(tr)
            if tr.trace_id in store.labels:
                b = b.with_outcome(store.labels[tr.trace_id])
            out.append({"trace_id": b.trace_id, "request_class": b.request_class, "arrival_s": b.arrival_s,
                        "latency_s": b.latency_s, "mode": b.mode.value, "outcome": b.outcome})
        return out

    def _live() -> LiveAnalyzer:
        if analyzer is None:
            raise HTTPException(404, "live analysis is off")
        return analyzer

    @app.get("/v1/predict")
    def predict(request_class: str):
        an = _live()
        with store.lock:
            metrics, labels = list(store.metrics), dict(store.labels)
        try:
            return json_safe(an.predict(clock(), request_class, traces=store.final_traces(), metrics=metrics,
                                        labels=labels))
        except NotReady as e:
            raise HTTPException(409, str(e))

    @app.get("/v1/audit/live")
    def audit_live():
        return json_safe(_live().snapshot(clock()))

    @app.get("/v1/audit/timeline")
    def audit_timeline(since: float | None = None):
        _live()
        points = list(timeline)
        return json_safe([p for p in points if since is None or p["t_s"] > since])

    @app.get("/v1/info")
    def info():
        res = spec.resilience
        return json_safe({
            "version": pronoia.__version__, "mode": mode, "now_s": clock(),
            "tiers": spec.features.tier_names(), "window_s": spec.features.window_s,
            "noise_declared": bool(spec.noise),
            "failure_mode": res.failure_mode.value if res else None,
            "breaker": dataclasses.asdict(res.breaker) if res else None,
            "replicate_attribute": spec.replicate_attribute,
            "live": dataclasses.asdict(live) if live is not None else None})

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("ui/")       # relative: also right behind a path prefix

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")

        @app.middleware("http")
        async def revalidate_ui(request: Request, call_next):
            response = await call_next(request)
            if request.url.path.startswith("/ui"):
                response.headers["Cache-Control"] = "no-cache"
            return response

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics_endpoint():
        text = _live().prometheus(clock(), ingested_bytes=dict(store.ingested_bytes))
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/v1/audit")
    def audit(quantile_count: int = 19):
        traces = store.final_traces()
        if len(traces) < 20:
            raise HTTPException(409, f"need at least 20 completed traces, have {len(traces)}")
        ds = build_dataset(spec, traces=traces, metrics=list(store.metrics), labels=dict(store.labels),
                           ground_truth=Schedule(store.ground_truth), run_id="live")
        report = run_audit(spec, [ds], quantile_count=quantile_count)
        report["ingested_bytes"] = dict(store.ingested_bytes)
        return json_safe(report)

    return app
