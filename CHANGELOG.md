# Changelog

## 0.1.0 (2026-12-24)

First public release.

- **Ingest**: OTLP/HTTP traces and metrics (JSON; protobuf with the `otlp-proto` extra), outcome
  labels and ground truth on separate endpoints; bounded in-memory store with eviction.
- **Behaviour extraction**: latency, mode and outcome per request from semantic conventions and
  declared mode rules; leakage-safe tiered features (export delay, in-flight spans excluded;
  cumulative counters enter as rates and histogram window means, never as levels).
- **Predictors**: climatology, persistence, gradient boosting, a NumPy neural network, and a
  resilience-aware predictor (Resilience4j-compatible count-based breaker replay; Monte-Carlo
  composition of the guarded path for latency).
- **Audit**: exact floor from a declared noise source (hindsight oracle), replicate floor from
  probe requests, floor / telemetry gap / model gap decomposition, efficiency, information
  yield per kB, significance-based floor-violation alarm.
- **Real time**: live analyser with prequential scoring, sliding-window audit, periodic refits,
  `GET /v1/predict`, `GET /v1/audit/live`, Prometheus `GET /metrics`.
- **Dashboard**: a dependency-free web page served at `/ui/` (live audit, decomposition per tier,
  efficiency over time, information yield, live predictions per class, traffic by mode; opens
  offline audit reports); `GET /v1/audit/timeline`, `GET /v1/info`; `pronoia replay --serve`
  replays a recorded run into it on a virtual clock.
- **Parallel audit**: `pronoia audit --jobs N` fits the latency quantile regressors in N threads,
  with identical results. (`pronoia demo` failed after this option was added; fixed, with a test
  that runs the demo through its audit.)
- **Correctness only where it is labelled**: the live analyser predicts P(correct) only for classes
  whose training requests carry outcome labels; other classes get latency and mode only.
- **OpenTelemetry Demo example**: `examples/otel-demo.yaml` is now the configuration verified on
  recorded runs of the demo's AI agent, replacing an unverified skeleton for LLM flags the demo
  no longer has.
- **Stable neural network**: latency quantiles are bounded to the training range plus two
  standard deviations (log space), so a network fitted on few requests cannot extrapolate
  to absurd latencies.
- **Asynchronous classes**: `classes.completion` measures latency to the end of the trace.
- **Reports**: every risk broken down by class and by run (`by_class`, `by_run`), the unit for
  confidence intervals over runs.
- **CLI**: `serve`, `audit` (leave-one-run-out), `replay` (the live analyser on a virtual clock),
  `demo` (synthetic run with known noise).
- **Deployment**: Dockerfile, Collector snippet, docker-compose with Collector and Prometheus.
- Proposed `resilience.*` span attributes (Weaver registry format, not yet validated).
