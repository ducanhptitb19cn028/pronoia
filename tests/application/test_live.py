"""The live analyser: prequential scoring, continuous refits, live predictions and metrics."""
import math
import re

import numpy as np
import pytest

from pronoia.application.live import LiveAnalyzer, LiveConfig, NotReady, replay_live
from pronoia.simulate import AI_ROUTE, PLAIN_ROUTE, demo_spec, simulate_run

CONFIG = LiveConfig(refit_every_s=60.0, history_s=600.0, audit_window_s=60.0, min_train=80, quantile_count=9,
                    predictors=("climatology", "persistence", "gbm", "resilience"),
                    params={"gbm": {"max_iter": 30}})


@pytest.fixture(scope="module")
def replayed():
    run = simulate_run(900, error_window=(250.0, 330.0))
    analyzer, timeline = replay_live(demo_spec(), traces=run.traces, metrics=run.metrics, labels=run.labels,
                                     ground_truth=run.ground_truth, config=CONFIG, tick_s=5.0)
    return run, analyzer, timeline


def test_every_request_is_scored_with_a_model_fitted_before_it_arrived(replayed):
    _, analyzer, _ = replayed
    trail = list(analyzer.scoring_trail)
    assert len(trail) > 500
    assert all(fitted_at <= arrival for arrival, fitted_at in trail)
    assert analyzer.stats["refits"] >= 5


def test_live_audit_respects_the_floor(replayed):
    _, _, timeline = replayed
    for snap in timeline:
        for section in snap["targets"].values():
            if section is not None:
                assert not any(r["floor_violation"] for r in section["rows"])


def test_breaker_awareness_shows_while_the_episode_is_in_the_window(replayed):
    _, _, timeline = replayed
    snap = next(s for s in timeline if s["t_s"] >= 320.0)
    mode = snap["targets"]["mode"]
    risks = {(r["predictor"], r["tier"]): r["risk"] for r in mode["rows"]}
    assert risks[("resilience", "T2")] < mode["climatology"]


def test_prediction_for_now_is_a_proper_distribution(replayed):
    run, analyzer, _ = replayed
    now = max(t.root().end_s for t in run.traces) + 10.0
    p = analyzer.predict(now, AI_ROUTE, traces=run.traces, metrics=run.metrics, labels=run.labels)
    q = p["latency"]["quantiles"]
    assert len(q) == 9 and all(b >= a for a, b in zip(q, q[1:]))
    assert sum(p["mode"]["probabilities"].values()) == pytest.approx(1.0)
    assert p["mode"]["predictor"] in CONFIG.predictors


def test_live_predictions_are_kept_for_every_class(replayed):
    _, analyzer, _ = replayed
    assert AI_ROUTE in analyzer.live_predictions


def test_prometheus_exposition_is_well_formed(replayed):
    _, analyzer, timeline = replayed
    text = analyzer.prometheus(timeline[-1]["t_s"], ingested_bytes={"traces": 10, "metrics": 0})
    line = re.compile(r'^pronoia_[a-z_]+(\{[a-z_]+="[^"]*"(,[a-z_]+="[^"]*")*\})? (-?[0-9.]+(e[-+]?[0-9]+)?|NaN|[+-]Inf)$')
    samples = [l for l in text.splitlines() if l and not l.startswith("#")]
    assert samples and all(line.match(l) for l in samples), [l for l in samples if not line.match(l)][:3]
    for name in ("pronoia_risk", "pronoia_efficiency", "pronoia_floor", "pronoia_requests_total",
                 "pronoia_predicted_latency_seconds", "pronoia_predicted_mode_probability"):
        assert any(l.startswith(name) for l in samples), name


def test_predict_before_any_model_is_refused():
    with pytest.raises(NotReady):
        LiveAnalyzer(demo_spec(), CONFIG).predict(0.0, AI_ROUTE, traces=[], metrics=[], labels={})


def test_correctness_is_predicted_only_for_classes_that_have_outcome_labels():
    run = simulate_run(600, plain_every=4, error_window=(150.0, 220.0))     # every 4th request is unlabelled /orders
    analyzer, _ = replay_live(demo_spec(), traces=run.traces, metrics=run.metrics, labels=run.labels,
                              ground_truth=run.ground_truth, config=CONFIG, tick_s=10.0)
    live = analyzer.live_predictions
    assert "outcome" in live[AI_ROUTE]
    assert PLAIN_ROUTE in live and "outcome" not in live[PLAIN_ROUTE]
    now = max(t.root().end_s for t in run.traces) + 10.0
    p = analyzer.predict(now, PLAIN_ROUTE, traces=run.traces, metrics=run.metrics, labels=run.labels)
    assert "outcome" not in p and "mode" in p
