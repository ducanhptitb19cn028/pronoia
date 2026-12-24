"""Command line.

    pronoia serve   --config C            OTLP/HTTP endpoint with live analysis
    pronoia audit   --config C RUN...     offline audit of recorded runs (leave-one-run-out)
    pronoia replay  --config C RUN        the live analyser over a recorded run, on a virtual clock
    pronoia demo    [--out DIR]           simulate runs with known noise, write them, audit them

Offline audits are what measured campaigns should use, because they add nothing to the system
under test while it runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pronoia
from pronoia.application.dataset import build_dataset
from pronoia.application.live import replay_live
from pronoia.application.models import PREDICTORS
from pronoia.application.run_audit import run_audit
from pronoia.infrastructure.config import load_live, load_spec
from pronoia.infrastructure.report import json_safe, summary_table
from pronoia.infrastructure.rundir import read_run, write_run

FAST = {"gbm": {"max_iter": 30}, "mlp": {"epochs": 15}}

DEMO_CONFIG = """\
# Pronoia configuration for the synthetic demo run (pronoia demo).
classes:
  attributes: [http.route]
outcome_from_mode: true
replicates:
  attribute: pronoia.probe.group
tiers:
  window_s: 30
  visibility_delay_s: 1
  levels:
    - name: T0
      metrics:
        - {name_regex: 'http\\.server\\.request\\.duration_(count|sum)'}
    - name: T2
      trace_hops: true
    - name: T3
      span_attributes: [resilience.degraded]
noise:
  - span: {service: mock-llm, kind: server}
    latency: {family: lognormal, median_s: 0.8, sigma: 0.6, per_output_token_s: 0.025}
    defaults: {output_tokens: 64}
resilience:
  entry: {service: llm-gateway, kind: server}
  guarded_call: {service: llm-gateway, kind: client}
  failure_mode: fail_open
  timeout_s: 10
  breaker: {window_size: 20, minimum_calls: 20, open_duration_s: 10, half_open_calls: 5}
live:
  refit_every_s: 60
  audit_window_s: 120
  min_train: 100
"""


def _write(obj, out: str) -> None:
    text = json.dumps(json_safe(obj), indent=2)
    if out == "-":
        sys.stdout.write(text + "\n")
    else:
        Path(out).write_text(text, encoding="utf-8")


def _audit(args) -> int:
    spec = load_spec(args.config)
    datasets = []
    for r in args.runs:
        run = read_run(r)
        datasets.append(build_dataset(spec, traces=run.traces, metrics=run.metrics, labels=run.labels,
                                      ground_truth=run.ground_truth, run_id=run.name))
    params = FAST if args.fast else {}
    gbm = {**params.get("gbm", {}), "n_jobs": args.jobs} if args.jobs > 1 else params.get("gbm")
    report = run_audit(spec, datasets, predictors=tuple(args.predictors.split(",")),
                       quantile_count=9 if args.fast and args.quantiles is None else (args.quantiles or 19),
                       gbm_params=gbm, mlp_params=params.get("mlp"))
    _write(report, args.out)
    if args.out != "-":
        sys.stdout.write(summary_table(report))
    return 0


def _replay(args) -> int:
    spec = load_spec(args.config)
    live = load_live(args.config)
    if args.fast:
        live = replace(live, quantile_count=9, params={**FAST, **dict(live.params)})
    run = read_run(args.run)
    if args.serve:
        import uvicorn
        from pronoia.infrastructure.replay import create_replay_app
        app = create_replay_app(spec, run, live=live, speed=args.speed, tick_s=1.0,
                                decision_wait_s=args.decision_wait_s)
        sys.stdout.write(f"replaying {run.name} at x{args.speed:g}: http://{args.host}:{args.port}/ui/\n")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0
    with open(args.out, "w", encoding="utf-8") as f:
        def on_tick(snap):
            f.write(json.dumps(json_safe(snap)) + "\n")
        analyzer, timeline = replay_live(spec, traces=run.traces, metrics=run.metrics, labels=run.labels,
                                         ground_truth=run.ground_truth, config=live, tick_s=args.tick_s,
                                         decision_wait_s=args.decision_wait_s, on_tick=on_tick)
    sys.stdout.write(f"{len(timeline)} ticks, {analyzer.stats['scored']} requests scored, "
                     f"{analyzer.stats['refits']} refits -> {args.out}\n")
    return 0


# Where each demo run puts its two faults (fractions of the run): (LLM errors, extra LLM latency).
# Every run contains both, at different places, so leave-one-run-out trains on both.
_FAULTS = [(0.15, 0.60), (0.45, 0.15), (0.70, 0.35)]
_FAULT_WIDTH = 0.12


def _demo(args) -> int:
    from pronoia.simulate import simulate_run
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    duration = args.requests * 0.5
    runs = []
    for k in range(args.runs):
        err, extra = _FAULTS[k % len(_FAULTS)]
        run = simulate_run(args.requests, seed=args.seed + k, plain_every=4, probe_every=5, edge_metrics=True,
                           error_window=(err * duration, (err + _FAULT_WIDTH) * duration),
                           extra_window=(extra * duration, (extra + _FAULT_WIDTH) * duration), extra_latency_s=1.5)
        runs.append(write_run(out / "runs" / f"run{k + 1}", traces=run.traces, metrics=run.metrics,
                              labels=run.labels, ground_truth=run.ground_truth))
    (out / "pronoia.yaml").write_text(DEMO_CONFIG, encoding="utf-8")
    sys.stdout.write(f"wrote {args.runs} runs of {args.requests} requests to {out / 'runs'} "
                     f"and the config to {out / 'pronoia.yaml'}\n")
    if args.no_audit:
        return 0
    return _audit(argparse.Namespace(config=str(out / "pronoia.yaml"), runs=[str(r) for r in runs], fast=args.fast,
                                     quantiles=None, predictors=",".join(PREDICTORS), jobs=1,
                                     out=str(out / "report.json")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pronoia", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"pronoia {pronoia.__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="OTLP/HTTP endpoint with live analysis")
    s.add_argument("--config", required=True)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=4318)
    s.add_argument("--decision-wait-s", type=float, default=10.0)
    s.add_argument("--tick-s", type=float, default=5.0)
    s.add_argument("--no-live", action="store_true", help="ingest and audit on request only")

    a = sub.add_parser("audit", help="audit recorded runs offline")
    a.add_argument("--config", required=True)
    a.add_argument("runs", nargs="+", help="run directories (traces/, metrics/, labels.jsonl, ground_truth.jsonl)")
    a.add_argument("--quantiles", type=int, default=None, help="quantile levels for latency (default 19)")
    a.add_argument("--predictors", default=",".join(PREDICTORS))
    a.add_argument("--fast", action="store_true", help="smaller models, for a quick look")
    a.add_argument("--jobs", type=int, default=1,
                   help="threads for the latency quantile regressors (results do not depend on it)")
    a.add_argument("--out", default="-")

    r = sub.add_parser("replay", help="run the live analyser over a recorded run")
    r.add_argument("--config", required=True)
    r.add_argument("run")
    r.add_argument("--tick-s", type=float, default=5.0)
    r.add_argument("--decision-wait-s", type=float, default=10.0)
    r.add_argument("--fast", action="store_true")
    r.add_argument("--out", default="timeline.jsonl")
    r.add_argument("--serve", action="store_true",
                   help="instead of writing a timeline, replay into the live service and its dashboard")
    r.add_argument("--speed", type=float, default=10.0, help="with --serve: recorded seconds per wall-clock second")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=4318)

    d = sub.add_parser("demo", help="simulate runs with known noise, write them and audit them")
    d.add_argument("--out", default="pronoia-demo")
    d.add_argument("--runs", type=int, default=3)
    d.add_argument("--requests", type=int, default=800, help="requests per run (one every 0.5 s)")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--fast", action="store_true")
    d.add_argument("--no-audit", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn
        from pronoia.infrastructure.api import create_app
        spec = load_spec(args.config)
        live = None if args.no_live else load_live(args.config)
        uvicorn.run(create_app(spec, decision_wait_s=args.decision_wait_s, live=live, background=live is not None,
                               tick_s=args.tick_s), host=args.host, port=args.port)
        return 0
    return {"audit": _audit, "replay": _replay, "demo": _demo}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
