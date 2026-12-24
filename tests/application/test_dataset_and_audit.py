"""Outer-loop tests: build a dataset from synthetic telemetry with a known noise process,
then audit it. The generator mirrors the testbed: a guarded AI call whose latency is
lognormal and whose failures follow an injected error-rate schedule."""
import math

import numpy as np
import pytest

from pronoia.application.dataset import build_dataset
from pronoia.application.run_audit import run_audit
from pronoia.simulate import demo_spec, simulate_run

def spec():
    return demo_spec()


def synthetic(n=600, seed=3, error_window=(200.0, 260.0)):
    run = simulate_run(n, seed=seed, error_window=error_window)
    return run.traces, run.labels, run.ground_truth


def test_dataset_has_one_row_per_request_with_tiered_features_and_oracle_scores():
    traces, labels, gt = synthetic(n=120)
    ds = build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1")
    assert len(ds.rows) == 120
    row = ds.rows[50]
    assert row.behaviour.request_class == "/nl" and row.behaviour.outcome is not None
    assert any(k.startswith("T2:hop:") for k in row.features)
    assert "res:T2:permit" in row.features
    assert len(row.ai_draws) <= 1 and all(d > 0 for d in row.ai_draws)
    assert math.isclose(sum(row.mode_oracle.values()), 1.0)


def test_replayed_breaker_opens_during_the_error_episode():
    traces, labels, gt = synthetic()
    ds = build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1")
    permits = [r.features["res:T2:permit"] for r in ds.rows if 240.0 < r.behaviour.arrival_s < 255.0]
    assert 0.0 in permits


def test_audit_respects_the_floor_and_reports_the_decomposition():
    traces, labels, gt = synthetic(n=900)
    ds = build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1")
    report = run_audit(spec(), [ds], targets=("latency", "mode"), predictors=("climatology", "gbm", "resilience"),
                       quantile_count=9, gbm_params={"max_iter": 40})
    for target in ("latency", "mode"):
        section = report["targets"][target]
        assert section["floor"] is not None
        assert section["climatology"] >= section["floor"]
        assert not any(r["floor_violation"] for r in section["rows"])
        assert {r["tier"] for r in section["rows"]} == {"T0", "T2", "T3"}
    mode_rows = {(r["predictor"], r["tier"]): r for r in report["targets"]["mode"]["rows"]}
    # The compiled breaker should beat the marginal on mode once trace outcomes are visible.
    assert mode_rows[("resilience", "T2")]["risk"] < report["targets"]["mode"]["climatology"]


# -- columns the new predictors read -----------------------------------------------------
from pronoia.application.dataset import features_at
from pronoia.simulate import PROBE_ATTRIBUTE


def _ds(n=300, **kw):
    traces, labels, gt = synthetic(n=n, **kw)
    return build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1"), traces


def test_guarded_call_is_kept_as_realised_facts():
    ds, traces = _ds(60)
    row = ds.rows[40]
    call = next(s for s in next(t for t in traces if t.trace_id == row.behaviour.trace_id).spans
                if s.service == "llm-gateway" and s.kind.value == "client")
    assert row.features["meta:call_s"] == pytest.approx(call.duration_s)
    assert row.features["meta:call_error"] in (0.0, 1.0)
    assert row.features["meta:rest_s"] == pytest.approx(row.behaviour.latency_s - call.duration_s)


def test_persistence_columns_summarise_visible_requests_of_the_same_class():
    ds, _ = _ds(200)
    row = ds.rows[150]
    t, delay, w = row.behaviour.arrival_s, spec().features.visibility_delay_s, spec().features.window_s
    seen = [r.behaviour for r in ds.rows
            if t - w <= r.behaviour.arrival_s + r.behaviour.latency_s + delay < t]
    assert row.features["pst:n"] == len(seen)
    assert row.features["pst:lat_q10"] == pytest.approx(np.median([b.latency_s for b in seen]))
    assert row.features["pst:mode=normal"] == pytest.approx(np.mean([b.mode.value == "normal" for b in seen]))


def test_replay_reports_the_median_of_recent_successful_calls():
    ds, _ = _ds(120)
    assert ds.rows[100].features["res:T2:call_median_s"] > 1.0


def test_replicates_and_settings_are_recorded():
    run = simulate_run(120, probe_every=4)
    ds = build_dataset(demo_spec(replicate_attribute=PROBE_ATTRIBUTE), traces=run.traces, metrics=[],
                       labels=run.labels, ground_truth=run.ground_truth, run_id="r1")
    assert sum(r.replicate == "probe" for r in ds.rows) == 30
    assert dict(ds.rows[0].setting)["error_rate"] == 0.0


def test_only_builds_the_requested_rows_with_full_context():
    traces, labels, gt = synthetic(n=200)
    full = build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1")
    want = {r.behaviour.trace_id for r in full.rows[150:160]}
    part = build_dataset(spec(), traces=traces, metrics=[], labels=labels, ground_truth=gt, run_id="r1", only=want)
    assert [r.behaviour.trace_id for r in part.rows] == [r.behaviour.trace_id for r in full.rows[150:160]]
    for a, b in zip(part.rows, full.rows[150:160]):
        assert a.features == b.features


def test_features_at_match_the_row_of_a_request_admitted_then():
    ds, traces = _ds(200)
    row = ds.rows[170]
    live = features_at(spec(), row.behaviour.arrival_s, row.behaviour.request_class, traces=traces, metrics=[],
                       labels=dict(synthetic(n=200)[1]))
    expected = {k: v for k, v in row.features.items() if not k.startswith("meta:")}
    assert set(live) == set(expected)
    for k, v in expected.items():
        assert (math.isnan(v) and math.isnan(live[k])) or live[k] == pytest.approx(v), k
