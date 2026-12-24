"""The live analyser: Pronoia in real time.

At every step it takes the traces that became final since the last step and:

1. builds their rows, using all retained telemetry as context;
2. scores each row prequentially, with the last model version fitted *before* the request
   arrived, against the climatological baseline and the hindsight oracle, and records the
   scores in a sliding-window ledger (the live audit);
3. refits all predictors on a sliding window of recent requests when a refit is due;
4. refreshes the predictive distribution of every request class for "now", choosing for each
   target the predictor with the lowest windowed risk.

``replay_live`` drives the same analyser over a recorded run on a virtual clock, so the live
audit can be reproduced and compared with the offline one.
"""
from __future__ import annotations

import math
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from pronoia.application.dataset import Row, build_dataset, features_at
from pronoia.application.models import PREDICTORS, TARGETS, ModelSet, label
from pronoia.application.run_audit import OracleQuantiles, floor_score, score
from pronoia.application.spec import AuditSpec
from pronoia.domain.behaviour import Behaviour, Mode
from pronoia.domain.ground_truth import Schedule
from pronoia.domain.prequential import Ledger
from pronoia.domain.scoring import quantile_levels
from pronoia.domain.telemetry import MetricSample, Trace


class NotReady(RuntimeError):
    """No model has been fitted yet."""


@dataclass(frozen=True)
class LiveConfig:
    refit_every_s: float = 60.0        # how often all predictors are refitted
    history_s: float = 1800.0          # training window
    audit_window_s: float = 300.0      # sliding window H of the live audit
    context_s: float = 600.0           # telemetry kept as context (features, breaker replay)
    min_train: int = 100               # requests needed before the first fit
    quantile_count: int = 19
    predictors: tuple[str, ...] = PREDICTORS
    targets: tuple[str, ...] = TARGETS
    params: Mapping[str, dict] = field(default_factory=dict)
    floor_tolerance: float = 1e-3
    keep_versions: int = 5


@dataclass
class _Version:
    fitted_at: float
    models: dict[str, ModelSet]


class LiveAnalyzer:
    def __init__(self, spec: AuditSpec, config: LiveConfig = LiveConfig()):
        self.spec, self.config = spec, config
        self.levels = quantile_levels(config.quantile_count)
        self.tiers = spec.features.tier_names()
        self.ledger = Ledger(config.audit_window_s, config.floor_tolerance)
        self.oracle_q = OracleQuantiles(self.levels)
        self.versions: list[_Version] = []
        self.train_rows: list[Row] = []
        self.processed: set[str] = set()
        self.last_fit = -math.inf
        self.volume_kb: dict[str, float] = {}
        self.counts: Counter = Counter()
        self.live_predictions: dict[str, dict] = {}
        self.scoring_trail: deque = deque(maxlen=100_000)     # (arrival, fitted_at) per scored request
        self.stats = {"rows": 0, "scored": 0, "unscored": 0, "refits": 0, "last_step_s": math.nan}
        self.lock = threading.RLock()

    # -- the step --------------------------------------------------------------------------------
    def step(self, now: float, *, traces: Sequence[Trace], metrics: Sequence[MetricSample],
             labels: Mapping[str, bool], ground_truth: Schedule) -> dict:
        traces = list(traces)
        current = {t.trace_id for t in traces}
        new_ids = current - self.processed
        rows: list[Row] = []
        if new_ids:
            ds = build_dataset(self.spec, traces=traces, metrics=list(metrics), labels=labels,
                               ground_truth=ground_truth, run_id="live", only=new_ids)
            rows = ds.rows
            with self.lock:
                self.volume_kb = ds.volume_kb
                for r in rows:
                    self.counts[(r.behaviour.request_class, r.behaviour.mode.value)] += 1
                self._score(rows)
                self.stats["rows"] += len(rows)        # before the refit, so no snapshot shows a model without its rows
        self.processed = (self.processed & current) | new_ids
        cutoff = now - self.config.history_s
        self.train_rows = [r for r in self.train_rows if r.behaviour.arrival_s >= cutoff] + rows
        refitted = False
        if now - self.last_fit >= self.config.refit_every_s and len(self.train_rows) >= self.config.min_train:
            self._refit(now)
            refitted = True
        if self.versions:
            classes = sorted({r.behaviour.request_class for r in self.train_rows})
            fresh = {c: self._predict(now, c, traces, metrics, labels) for c in classes}
            with self.lock:
                self.live_predictions = fresh
        self.stats["last_step_s"] = now
        return {"new_rows": len(rows), "refitted": refitted}

    def _score(self, rows: list[Row]) -> None:
        by_version: dict[int, list[Row]] = {}
        for r in rows:
            v = self._version_for(r.behaviour.arrival_s)
            if v is None:
                self.stats["unscored"] += 1
                continue
            by_version.setdefault(v, []).append(r)
        for v, batch in by_version.items():
            version = self.versions[v]
            for target, ms in version.models.items():
                labelled = [r for r in batch if label(r, target) is not None]
                if not labelled:
                    continue
                preds = ms.predict(labelled)
                clim = ms.predict_climatology(labelled)
                for j, r in enumerate(labelled):
                    y = label(r, target)
                    scores = {k: score(target, self.levels, p[j], y) for k, p in preds.items()}
                    self.ledger.add(target, r.behaviour.arrival_s, scores,
                                    climatology=score(target, self.levels, clim[j], y),
                                    floor=floor_score(r, target, self.levels, self.oracle_q))
            for r in batch:
                self.scoring_trail.append((r.behaviour.arrival_s, version.fitted_at))
            self.stats["scored"] += len(batch)

    def _version_for(self, arrival_s: float) -> int | None:
        best = None
        for i, v in enumerate(self.versions):
            if v.fitted_at <= arrival_s:
                best = i
        return best

    def _refit(self, now: float) -> None:
        models = {}
        for target in self.config.targets:
            labelled = [r for r in self.train_rows if label(r, target) is not None]
            if len({label(r, target) for r in labelled}) and len(labelled) >= self.config.min_train:
                models[target] = ModelSet(self.spec, target, self.levels, self.config.predictors,
                                          dict(self.config.params)).fit(labelled)
        with self.lock:
            self.versions = (self.versions + [_Version(now, models)])[-self.config.keep_versions:]
            self.last_fit = now
            self.stats["refits"] += 1

    # -- predictions for "now" -----------------------------------------------------------------
    def _predict(self, now, request_class, traces, metrics, labels) -> dict:
        version = self.versions[-1]
        feats = features_at(self.spec, now, request_class, traces=list(traces), metrics=list(metrics), labels=labels)
        probe = Row("live", Behaviour("", request_class, now, math.nan, Mode.NORMAL), feats)
        out = {"request_class": request_class, "t_s": now, "model_fitted_at": version.fitted_at}
        labelled = any(r.behaviour.request_class == request_class and r.behaviour.outcome is not None
                       for r in self.train_rows)
        for target, ms in version.models.items():
            if target == "outcome" and not labelled:      # no outcome labels for this class: nothing to predict
                continue
            preds = ms.predict([probe])
            key = self.ledger.best(target, now)
            if key not in preds:
                key = ("climatology", self.tiers[0])
            value = preds[key][0]
            entry = {"predictor": key[0], "tier": key[1]}
            if target == "latency":
                entry.update(levels=self.levels.tolist(), quantiles=[float(v) for v in np.asarray(value)])
            else:
                entry["probabilities"] = {str(k): float(v) for k, v in value.items()}
            out[target] = entry
        return out

    def predict(self, now: float, request_class: str, *, traces: Sequence[Trace],
                metrics: Sequence[MetricSample], labels: Mapping[str, bool]) -> dict:
        if not self.versions:
            raise NotReady("no model fitted yet")
        return self._predict(now, request_class, traces, metrics, labels)

    # -- reporting -----------------------------------------------------------------------------
    def snapshot(self, now: float) -> dict:
        with self.lock:
            return {
                "t_s": now,
                "model_versions": [v.fitted_at for v in self.versions],
                "training_requests": len(self.train_rows),
                "stats": dict(self.stats),
                "targets": {t: self.ledger.summary(t, now, self.tiers, self.volume_kb) for t in self.config.targets},
                "predictions": dict(self.live_predictions),
                "counts": self._counts_by_class(),
            }

    def _counts_by_class(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for (cls, mode), n in self.counts.items():
            out.setdefault(cls, {})[mode] = n
        return out

    def prometheus(self, now: float, ingested_bytes: Mapping[str, int] | None = None) -> str:
        snap = self.snapshot(now)
        m = _Exposition()
        m.family("pronoia_requests_total", "counter", "Requests whose behaviour Pronoia extracted.")
        for (cls, mode), n in sorted(self.counts.items()):
            m.sample("pronoia_requests_total", n, request_class=cls, mode=mode)
        m.family("pronoia_ingested_bytes_total", "counter", "OTLP payload bytes received.")
        for signal, n in sorted((ingested_bytes or {}).items()):
            m.sample("pronoia_ingested_bytes_total", n, signal=signal)
        m.family("pronoia_model_age_seconds", "gauge", "Time since the last refit.")
        m.sample("pronoia_model_age_seconds", now - self.last_fit if self.versions else math.nan)
        for name, help_ in [("pronoia_audit_window_requests", "Requests in the live audit window."),
                            ("pronoia_climatology_risk", "Windowed risk of the per-class marginal."),
                            ("pronoia_floor", "Windowed risk of the hindsight oracle (the floor).")]:
            m.family(name, "gauge", help_)
        for name, help_ in [("pronoia_risk", "Windowed prequential risk (CRPS for latency, bits otherwise)."),
                            ("pronoia_efficiency", "Predictability efficiency eta."),
                            ("pronoia_model_gap", "Risk above the best predictor on the tier."),
                            ("pronoia_floor_violation", "1 if the predictor beats the floor significantly (leakage or a wrong noise declaration).")]:
            m.family(name, "gauge", help_)
        m.family("pronoia_telemetry_gap", "gauge", "Best risk on the tier minus the floor.")
        m.family("pronoia_information_yield", "gauge", "Loss removed per extra kB of telemetry.")
        for target, s in snap["targets"].items():
            if s is None:
                continue
            m.sample("pronoia_audit_window_requests", s["requests"], target=target)
            m.sample("pronoia_climatology_risk", s["climatology"], target=target)
            m.sample("pronoia_floor", math.nan if s["floor"] is None else s["floor"], target=target)
            gaps = {}
            for r in s["rows"]:
                lab = dict(target=target, predictor=r["predictor"], tier=r["tier"])
                m.sample("pronoia_risk", r["risk"], **lab)
                m.sample("pronoia_efficiency", r["efficiency"], **lab)
                m.sample("pronoia_model_gap", r["model_gap"], **lab)
                m.sample("pronoia_floor_violation", float(r["floor_violation"]), **lab)
                gaps[r["tier"]] = r["telemetry_gap"]
            for tier, g in gaps.items():
                m.sample("pronoia_telemetry_gap", g, target=target, tier=tier)
            for tier, v in (s.get("information_yield") or {}).items():
                m.sample("pronoia_information_yield", v, target=target, tier=tier)
        m.family("pronoia_predicted_latency_seconds", "gauge", "Predicted latency quantile for a request admitted now.")
        m.family("pronoia_predicted_mode_probability", "gauge", "Predicted probability of each mode now.")
        m.family("pronoia_predicted_correct_probability", "gauge", "Predicted probability of a correct answer now.")
        with self.lock:
            live = dict(self.live_predictions)
        for cls, p in sorted(live.items()):
            if "latency" in p:
                for lv, q in zip(p["latency"]["levels"], p["latency"]["quantiles"]):
                    m.sample("pronoia_predicted_latency_seconds", q, request_class=cls, quantile=f"{lv:.4g}")
            for mode, prob in sorted(p.get("mode", {}).get("probabilities", {}).items()):
                m.sample("pronoia_predicted_mode_probability", prob, request_class=cls, mode=mode)
            if "outcome" in p:
                m.sample("pronoia_predicted_correct_probability",
                         p["outcome"]["probabilities"].get("True", 0.0), request_class=cls)
        return m.text()


class _Exposition:
    """Prometheus text exposition format 0.0.4."""

    def __init__(self):
        self.lines: list[str] = []

    def family(self, name: str, kind: str, help_: str) -> None:
        self.lines += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}"]

    @staticmethod
    def _escape(v: str) -> str:
        return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    def sample(self, name: str, value: float, **labels) -> None:
        value = float(value)
        text = "NaN" if math.isnan(value) else ("+Inf" if value == math.inf else "-Inf" if value == -math.inf else repr(value))
        lab = ",".join(f'{k}="{self._escape(v)}"' for k, v in labels.items())
        self.lines.append(f"{name}{{{lab}}} {text}" if lab else f"{name} {text}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def replay_live(spec: AuditSpec, *, traces: Sequence[Trace], metrics: Sequence[MetricSample],
                labels: Mapping[str, bool], ground_truth: Schedule, config: LiveConfig = LiveConfig(),
                tick_s: float = 5.0, decision_wait_s: float = 10.0,
                on_tick: Callable[[dict], None] | None = None) -> tuple[LiveAnalyzer, list[dict]]:
    """Run the live analyser over a recorded run on a virtual clock.

    A trace becomes final ``visibility_delay_s + decision_wait_s`` after its last span ends,
    as in the live store; a metric sample is available ``metric_delay_s`` after it was taken.
    Returns the analyser and the snapshot taken after every tick.
    """
    fx = spec.features
    final_at = sorted(((t.end_s + fx.visibility_delay_s + decision_wait_s, t) for t in traces), key=lambda e: e[0])
    samples = sorted(metrics, key=lambda m: m.t_s)
    analyzer = LiveAnalyzer(spec, config)
    if not final_at:
        return analyzer, []
    t = min(tr.root().start_s for tr in traces)
    end = final_at[-1][0] + tick_s
    timeline = []
    while t <= end:
        visible = [tr for f, tr in final_at if t - config.context_s <= f <= t]
        ms = [m for m in samples if t - config.context_s <= m.t_s + fx.metric_delay_s <= t]
        analyzer.step(t, traces=visible, metrics=ms, labels=labels, ground_truth=ground_truth)
        snap = analyzer.snapshot(t)
        timeline.append(snap)
        if on_tick is not None:
            on_tick(snap)
        t += tick_s
    return analyzer, timeline
