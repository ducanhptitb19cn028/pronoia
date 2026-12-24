"""Command line: demo -> files -> audit and replay, as a community user would run them."""
import json

import pytest

import pronoia
from pronoia.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and pronoia.__version__ in capsys.readouterr().out


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    assert main(["demo", "--out", str(out), "--runs", "3", "--requests", "400", "--no-audit"]) == 0
    return out


def test_demo_writes_run_directories_and_their_config(demo_dir):
    assert (demo_dir / "pronoia.yaml").exists()
    for run in ("run1", "run2", "run3"):
        for f in ("traces/traces.jsonl", "metrics/metrics.jsonl", "labels.jsonl", "ground_truth.jsonl"):
            assert (demo_dir / "runs" / run / f).exists(), f"{run}/{f}"


def test_every_demo_run_contains_both_faults(demo_dir):
    from pronoia.infrastructure.rundir import read_run
    for run in ("run1", "run2", "run3"):
        values = [v for _, v in read_run(demo_dir / "runs" / run).ground_truth.events]
        assert any(v.get("error_rate", 0) > 0 for v in values)
        assert any(v.get("extra_latency_s", 0) > 0 for v in values)


def test_audit_reads_the_recorded_runs(demo_dir):
    out = demo_dir / "report.json"
    runs = [str(demo_dir / "runs" / r) for r in ("run1", "run2", "run3")]
    assert main(["audit", "--config", str(demo_dir / "pronoia.yaml"), *runs, "--fast", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["folds"] == "leave-one-run-out"
    for target in ("latency", "mode", "outcome"):
        section = report["targets"][target]
        assert section["floor"] is not None
        assert not any(r["floor_violation"] for r in section["rows"])
    assert report["targets"]["latency"]["replicate_floor"]["requests"] > 0
    assert {"/nl", "/orders"} <= set(report["targets"]["latency"]["by_class"])


def test_replay_writes_the_live_timeline(demo_dir):
    out = demo_dir / "timeline.jsonl"
    assert main(["replay", "--config", str(demo_dir / "pronoia.yaml"), str(demo_dir / "runs" / "run1"),
                 "--fast", "--tick-s", "10", "--out", str(out)]) == 0
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) > 10 and lines[-1]["targets"]["mode"] is not None
    assert any(l["model_versions"] for l in lines)


def test_replay_serve_builds_the_dashboard_app_instead_of_writing_a_timeline(demo_dir, monkeypatch):
    served = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, **kw: served.update(app=app, host=host, port=port))
    rc = main(["replay", "--config", str(demo_dir / "pronoia.yaml"), str(demo_dir / "runs" / "run1"),
               "--fast", "--serve", "--speed", "20", "--port", "4399"])
    assert rc == 0 and served["port"] == 4399 and served["host"] == "127.0.0.1"
    assert served["app"].state.feeder.step_s == 20.0


def test_audit_jobs_fits_the_quantile_regressors_in_parallel(demo_dir, monkeypatch):
    seen = {}

    def fake_run_audit(spec, datasets, **kw):
        seen.update(kw)
        return {"tiers": [], "runs": [], "requests": 0, "targets": {}}
    monkeypatch.setattr("pronoia.cli.run_audit", fake_run_audit)
    monkeypatch.setattr("pronoia.cli.summary_table", lambda report: "")
    runs = sorted(str(p) for p in (demo_dir / "runs").iterdir())
    assert main(["audit", "--config", str(demo_dir / "pronoia.yaml"), *runs, "--fast", "--jobs", "6",
                 "--out", str(demo_dir / "jobs.json")]) == 0
    assert seen["gbm_params"]["n_jobs"] == 6 and seen["gbm_params"]["max_iter"] == 30


def test_demo_audits_the_runs_it_wrote(tmp_path, monkeypatch):
    seen = {}

    def fake_run_audit(spec, datasets, **kw):
        seen.update(runs=len(datasets), **kw)
        return {"tiers": [], "runs": [], "requests": 0, "targets": {}}
    monkeypatch.setattr("pronoia.cli.run_audit", fake_run_audit)
    monkeypatch.setattr("pronoia.cli.summary_table", lambda report: "")
    assert main(["demo", "--out", str(tmp_path), "--runs", "3", "--requests", "200", "--fast"]) == 0
    assert seen["runs"] == 3 and (tmp_path / "report.json").exists()
