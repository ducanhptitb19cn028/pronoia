# Pronoia

*Pronoia* (Greek πρόνοια, "foresight") is an AI-driven observability framework for
OpenTelemetry. It analyses the behaviour of the requests of a microservice application in
real time. It predicts how each request will behave, and it audits how good those
predictions are, and how good any prediction could be.

```
your services --OTLP--> OpenTelemetry Collector --+--> Tempo / Prometheus / ...   (unchanged)
                                                  +--> Pronoia   (one extra exporter)
                                                         |
                    predictions, live audit, Prometheus metrics, reports
```

## Why

Observability tools show what has happened. Research predictors forecast latency, but they are
judged only by their accuracy, so nobody can tell whether an error of 0.3 s is good. Pronoia
adds three things.

- **Behaviour beyond latency.** For each request Pronoia predicts three things: its
  **latency**, its **mode** (normal, degraded by a fallback, rejected, timed out) and, when
  outcome labels are supplied, its **outcome** (was the answer correct?). A fail-open circuit
  breaker can make a service faster *and* wrong at the same time; latency alone misses that.
- **Resilience awareness.** Pronoia compiles the declared circuit-breaker configuration (it can
  import Resilience4j's `application.yml`) into a state machine. It replays that machine over
  the call outcomes visible in the traces, so it can anticipate mode switches.
- **Self-assessment.** Every prediction is scored against a **floor**: the loss of a hindsight
  oracle that knows everything except the random draws of a declared noise source. Each
  predictor's loss then splits into the floor, a **telemetry gap** (only new signals can close
  it) and a **model gap** (a better model can close it). Each telemetry tier is valued by the
  loss it removes **per kilobyte**.

| Measure | Meaning |
|---|---|
| Floor | Lowest loss any predictor can reach; exact when a noise source is declared, estimated from identical probe requests otherwise |
| Telemetry gap | Best loss on a tier minus the floor |
| Model gap | A predictor's loss minus the best loss on its tier |
| Efficiency η | 0 = no better than the per-class marginal, 1 = at the floor |
| Information yield | Loss removed by a tier per extra kB of telemetry |

## Try it in one minute

```bash
pip install -e ".[dev]"
pronoia demo --fast          # simulate three runs with known noise, write them, audit them (~30 s)
```

`pronoia demo` writes run directories and a matching configuration to `pronoia-demo/`, so you
can rerun the audit (`pronoia audit`) or the live analyser (`pronoia replay`) on them. To watch
the live analyser work through a run in the dashboard:

```bash
pronoia replay --config pronoia-demo/pronoia.yaml pronoia-demo/runs/run1 --serve --speed 10
# open http://127.0.0.1:4318/ui/
```

The dashboard replaying a recorded run of the reference testbed: the predictability audit for
the mode of each request (floor, telemetry gap and model gap per tier), live predictions per
class, efficiency over time and the information yield of each tier.

![Predictability audit, mode](docs/screenshots/dashboard-audit-mode.jpg)
![Efficiency over time and information yield](docs/screenshots/dashboard-efficiency-yield.jpg)

## Attach it to your system

1. Write a configuration. [`deploy/pronoia.yaml`](deploy/pronoia.yaml) is a generic start;
   [`examples/`](examples/) has complete ones: an AI-hybrid ERP testbed with a declared noise
   source and breaker, and the [OpenTelemetry Demo](https://opentelemetry.io/docs/demo/)'s AI
   agent, which needed declarations only. All keys are described in
   [docs/configuration.md](docs/configuration.md).
2. Add one exporter to your Collector ([`deploy/collector-snippet.yaml`](deploy/collector-snippet.yaml)).
3. Run Pronoia:

```bash
pronoia serve --config pronoia.yaml --port 4318
# or: docker compose -f deploy/docker-compose.yaml up --build   (Collector + Pronoia + Prometheus)
```

| Endpoint | |
|---|---|
| `POST /v1/traces`, `POST /v1/metrics` | OTLP/HTTP ingest. JSON always works; protobuf needs the `otlp-proto` extra |
| `POST /v1/labels` | Outcome labels: `[{"trace_id", "outcome"}]` |
| `POST /v1/ground-truth` | Known settings, e.g. a fault schedule: `[{"t_s", "values"}]`; used by the oracle only |
| `GET /v1/predict?request_class=...` | Predictive distribution of latency, mode and outcome for a request admitted now |
| `GET /v1/audit/live` | The live audit over the sliding window, with the live predictions per class |
| `GET /v1/audit/timeline?since=...` | One point per live step (the dashboard's history) |
| `GET /v1/info` | Version, tiers, declarations in force, live settings |
| `GET /ui/` | The dashboard: live audit, decomposition, efficiency over time, yield, predictions; opens offline reports |
| `GET /metrics` | Prometheus text format (below) |
| `POST /v1/audit` | Offline-style audit of the buffered telemetry |
| `GET /v1/behaviours` | The behaviour records extracted so far |

Exported metrics (`GET /metrics`):

| Metric | Labels |
|---|---|
| `pronoia_predicted_latency_seconds` | `request_class`, `quantile` |
| `pronoia_predicted_mode_probability` | `request_class`, `mode` |
| `pronoia_predicted_correct_probability` | `request_class` |
| `pronoia_risk`, `pronoia_efficiency`, `pronoia_model_gap`, `pronoia_floor_violation` | `target`, `predictor`, `tier` |
| `pronoia_floor`, `pronoia_climatology_risk`, `pronoia_audit_window_requests` | `target` |
| `pronoia_telemetry_gap`, `pronoia_information_yield` | `target`, `tier` |
| `pronoia_requests_total` | `request_class`, `mode` |
| `pronoia_ingested_bytes_total` | `signal` |
| `pronoia_model_age_seconds` | |

For **measured experiments**, record the run with the Collector's `file` exporter and analyse
it afterwards, so Pronoia adds no load to the system under test:

```bash
pronoia audit  --config pronoia.yaml runs/run01 runs/run02 ... --out report.json   # leave-one-run-out
                                                    # add --jobs 6 to fit in 6 threads
pronoia replay --config pronoia.yaml runs/run01 --out timeline.jsonl              # the live audit, replayed
```

## How it works

Three stages run continuously (and offline, with the same code):

1. **Behaviour extraction.** When a trace completes, Pronoia derives the latency, mode and
   outcome of its root request. For every admission time it rebuilds the telemetry that was
   *visible* then, tier by tier. Spans still in flight or not yet exported are excluded, so no
   prediction can look ahead.
2. **Prediction.** A ladder of predictors, refitted on a sliding window:

   | Predictor | Reads | |
   |---|---|---|
   | `climatology` | request class | per-class marginal; defines η = 0 |
   | `persistence` | recent requests of the class | empirical distribution of the last window |
   | `gbm` | tier features | gradient-boosted quantile regression / classification |
   | `mlp` | tier features | neural network with non-crossing quantile and softmax heads |
   | `resilience` | replayed breaker state | state machine for mode/outcome; Monte-Carlo composition of the guarded path for latency |

3. **Audit.** Each request is scored *prequentially*, with the last model fitted before it
   arrived, against the per-class baseline and the oracle. Scores are averaged over a sliding
   window. A predictor that beats the floor significantly raises an alarm, because that means
   leakage or a wrong noise declaration.

Pronoia reads telemetry only through OTLP and OpenTelemetry semantic conventions and never
imports application code. OpenTelemetry has no convention for circuit-breaker state or degraded
responses. Pronoia proposes `resilience.*` attributes in [`semconv/registry/`](semconv/registry/).
See [docs/design.md](docs/design.md) for the architecture and the bound.

## Development

```bash
pip install -e ".[dev,otlp-proto]"
pytest -q
```

The code is layered (domain, application, predictors, infrastructure) and developed test-first;
see [CONTRIBUTING.md](CONTRIBUTING.md).

## Status

Version 0.1.0. This is a research prototype: the interfaces may change. See [CHANGELOG.md](CHANGELOG.md).

## License

MIT, © The Pronoia Authors.
