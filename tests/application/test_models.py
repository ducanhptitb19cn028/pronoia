"""The predictor set shared by the offline audit and the live analyser."""
import copy

import numpy as np
import pytest

from pronoia.application.dataset import build_dataset
from pronoia.application.models import ModelSet, label
from pronoia.application.run_audit import run_audit
from pronoia.domain.scoring import quantile_levels
from pronoia.simulate import PROBE_ATTRIBUTE, demo_spec, simulate_run

LEVELS = quantile_levels(9)
FAST = {"gbm": {"max_iter": 30}, "mlp": {"epochs": 15}}


@pytest.fixture(scope="module")
def rows():
    run = simulate_run(700)
    return build_dataset(demo_spec(), traces=run.traces, metrics=[], labels=run.labels,
                         ground_truth=run.ground_truth, run_id="r").rows


def test_every_rung_is_fitted_on_its_tiers(rows):
    ms = ModelSet(demo_spec(), "latency", LEVELS, params=FAST).fit(rows[:500])
    keys = set(ms.predict(rows[500:520]))
    assert {("climatology", t) for t in ("T0", "T2", "T3")} <= keys
    assert ("persistence", "T0") not in keys and ("persistence", "T2") in keys
    assert {("gbm", "T3"), ("mlp", "T3"), ("resilience", "T2")} <= keys


def test_predictions_never_see_realised_facts(rows):
    ms = ModelSet(demo_spec(), "latency", LEVELS, params=FAST).fit(rows[:500])
    test = rows[500:540]
    tampered = copy.deepcopy(test)
    for r in tampered:
        for k in r.features:
            if k.startswith("meta:"):
                r.features[k] = 99.0
    a, b = ms.predict(test), ms.predict(tampered)
    for key in a:
        assert np.allclose(np.asarray(a[key]), np.asarray(b[key])), key


def test_labels_follow_the_target(rows):
    r = rows[10]
    assert label(r, "latency") == r.behaviour.latency_s
    assert label(r, "mode") == r.behaviour.mode.value
    assert label(r, "outcome") in ("True", "False")


def test_audit_reports_all_rungs_and_the_replicate_floor():
    run = simulate_run(800, probe_every=3)
    spec = demo_spec(replicate_attribute=PROBE_ATTRIBUTE)
    ds = build_dataset(spec, traces=run.traces, metrics=[], labels=run.labels,
                       ground_truth=run.ground_truth, run_id="r")
    report = run_audit(spec, [ds], targets=("latency", "mode", "outcome"), quantile_count=9,
                       gbm_params=FAST["gbm"], mlp_params=FAST["mlp"])
    lat = report["targets"]["latency"]
    assert {r["predictor"] for r in lat["rows"]} == {"climatology", "persistence", "gbm", "mlp", "resilience"}
    assert not any(r["floor_violation"] for t in report["targets"].values() for r in t["rows"])
    rep = lat["replicate_floor"]
    assert rep["requests"] > 0 and rep["value"] > lat["floor"] * 0.5


def test_audit_without_noise_or_replicates_reports_gaps_without_a_floor():
    from dataclasses import replace

    from pronoia.application.dataset import build_dataset
    from pronoia.application.run_audit import run_audit
    from pronoia.simulate import demo_spec, simulate_run
    spec = replace(demo_spec(), noise=(), resilience=None, outcome_from_mode=False)
    datasets = []
    for seed in (1, 2):
        run = simulate_run(240, seed=seed, error_window=(40.0, 70.0))
        datasets.append(build_dataset(spec, traces=run.traces, metrics=run.metrics, labels=run.labels,
                                      ground_truth=run.ground_truth, run_id=f"r{seed}"))
    report = run_audit(spec, datasets, predictors=("climatology", "persistence", "gbm"), quantile_count=9,
                       gbm_params={"max_iter": 20})
    lat = report["targets"]["latency"]
    assert lat["floor"] is None and lat["rows"]
    import math
    assert all(math.isfinite(r["model_gap"]) and math.isnan(r["efficiency"]) for r in lat["rows"])
    assert lat["information_yield"]["T2"] > 0          # traces still pay for themselves


def test_report_breaks_every_risk_down_by_run_and_class_for_confidence_intervals():
    from pronoia.application.dataset import build_dataset
    from pronoia.application.run_audit import run_audit
    from pronoia.simulate import demo_spec, simulate_run
    spec = demo_spec()
    datasets = []
    for seed in (1, 2, 3):
        run = simulate_run(200, seed=seed, plain_every=4, error_window=(30.0, 60.0))
        datasets.append(build_dataset(spec, traces=run.traces, metrics=run.metrics, labels=run.labels,
                                      ground_truth=run.ground_truth, run_id=f"run{seed}"))
    report = run_audit(spec, datasets, predictors=("climatology", "gbm"), quantile_count=9, gbm_params={"max_iter": 10})
    lat = report["targets"]["latency"]
    assert set(lat["by_run"]) == {"run1", "run2", "run3"}
    assert sum(e["requests"] for e in lat["by_run"].values()) == lat["evaluated_requests"]
    one = lat["by_run"]["run2"]
    assert one["floor"] is not None and "gbm@T2" in one["risks"]
    assert set(one["by_class"]) == {"/nl", "/orders"}
    assert sum(e["requests"] for e in one["by_class"].values()) == one["requests"]
