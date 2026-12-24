"""Run directories: what the Collector's file exporter and the load generator leave behind.

    <run>/traces/*.json[l]     OTLP/JSON trace exports (one document per file or per line)
    <run>/metrics/*.json[l]    OTLP/JSON metric exports (optional)
    <run>/labels.jsonl         {"trace_id": ..., "outcome": true|false}   (optional)
    <run>/ground_truth.jsonl   {"t_s": ..., "values": {...}}              (optional)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pronoia.domain.ground_truth import Schedule
from pronoia.domain.telemetry import MetricSample, Trace
from pronoia.infrastructure.otlp_json import (group_traces, metrics_to_otlp, parse_otlp_metrics,
                                              parse_otlp_traces, traces_to_otlp)


@dataclass
class RecordedRun:
    name: str
    traces: list[Trace]
    metrics: list[MetricSample]
    labels: dict[str, bool]
    ground_truth: Schedule


def _json_docs(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    try:
        yield json.loads(text)
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)


def read_run(run_dir: str | Path) -> RecordedRun:
    run_dir = Path(run_dir)
    spans, metrics = [], []
    for f in sorted((run_dir / "traces").glob("*.json*")):
        for doc in _json_docs(f):
            spans.extend(parse_otlp_traces(doc.get("trace", doc)))
    if (run_dir / "metrics").exists():
        for f in sorted((run_dir / "metrics").glob("*.json*")):
            for doc in _json_docs(f):
                metrics.extend(parse_otlp_metrics(doc))
    labels = {}
    if (run_dir / "labels.jsonl").exists():
        labels = {d["trace_id"]: bool(d["outcome"]) for d in _json_docs(run_dir / "labels.jsonl")}
    gt = Schedule()
    if (run_dir / "ground_truth.jsonl").exists():
        gt = Schedule((d["t_s"], d["values"]) for d in _json_docs(run_dir / "ground_truth.jsonl"))
    return RecordedRun(run_dir.name, group_traces(spans), metrics, labels, gt)


def _chunks(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i: i + size]


def write_run(run_dir: str | Path, *, traces: list[Trace], metrics: list[MetricSample] = (),
              labels: dict[str, bool] | None = None, ground_truth: Schedule | None = None,
              batch: int = 200) -> Path:
    """Write a run in the layout above, traces in batches as an exporter would."""
    run_dir = Path(run_dir)
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "traces" / "traces.jsonl", "w", encoding="utf-8") as f:
        for chunk in _chunks(list(traces), batch):
            f.write(json.dumps(traces_to_otlp(chunk)) + "\n")
    if metrics:
        (run_dir / "metrics").mkdir(exist_ok=True)
        with open(run_dir / "metrics" / "metrics.jsonl", "w", encoding="utf-8") as f:
            for chunk in _chunks(list(metrics), batch):
                f.write(json.dumps(metrics_to_otlp(chunk)) + "\n")
    if labels:
        with open(run_dir / "labels.jsonl", "w", encoding="utf-8") as f:
            for tid, ok in labels.items():
                f.write(json.dumps({"trace_id": tid, "outcome": ok}) + "\n")
    if ground_truth is not None and len(ground_truth):
        with open(run_dir / "ground_truth.jsonl", "w", encoding="utf-8") as f:
            for t, values in ground_truth.events:
                f.write(json.dumps({"t_s": t, "values": values}) + "\n")
    return run_dir
