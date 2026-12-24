# Configuration

One YAML file describes the system to Pronoia. Every section is optional except `tiers`.
Relative paths are resolved against the file. `${VAR:default}` placeholders are read from the
environment.

```yaml
classes:            # how requests are grouped
modes:              # how a request's mode is read from its spans (defaults below)
outcome_from_mode:  # the oracle's outcome follows from its mode distribution
tiers:              # which telemetry each tier adds
noise:              # declared noise sources -> exact floor
resilience:         # declared breaker -> resilience-aware predictor and oracle
replicates:         # probe requests -> replicate floor estimate
live:               # the live analyser
```

## `classes`

```yaml
classes:
  attributes: [http.request.method, http.route]    # attributes of the root span
```

A request's class is the tuple of these attributes on its root span.

```yaml
classes:
  attributes: [http.request.method, url.path]
  completion: ["POST /api/v1/assist/async"]          # classes whose latency is completion time
```

For a class listed under `completion`, latency runs from the root span's start to the end of
the trace, not to the end of the root span. Use it for asynchronous requests whose root answers
`202 Accepted` at once while the work continues in the same trace (a consumer that continues
the trace context).

## `modes`

The default rules are checked in order, and the first match wins:

| Mode | When |
|---|---|
| `rejected` | the root span has `http.response.status_code` ≥ 500 or = 429 |
| `timeout` | the root span has `error.type` containing "timeout" |
| `degraded` | any span has `resilience.degraded = true` |
| `normal` | otherwise |

To change them, list rules with conditions (`scope: root|any`, `attribute`,
`op: exists|eq|ne|gt|gte|lt|lte|in|contains`, `value`); a rule matches when all its
conditions hold:

```yaml
modes:
  - mode: degraded
    when: [{scope: any, attribute: app.fallback, op: eq, value: true}]
```

## `outcome_from_mode`

Outcomes always come from labels: send them to `POST /v1/labels`, or write them to `labels.jsonl`
in a recorded run. A request without a label has no outcome and is left out of the outcome target.

`outcome_from_mode` shapes only the hindsight oracle. When `true`, the oracle takes a labelled
answer to be wrong exactly when its request did not complete normally, so its outcome distribution
follows from its mode distribution: P(wrong) = 1 − P(normal). Declare it when the answer of a
normal request is known to be right and a fallback is known to be wrong, as with a deterministic
extractor behind a gateway. Without it the outcome target has no floor.

## `tiers`

```yaml
tiers:
  window_s: 30               # features summarise the last 30 s of visible telemetry
  visibility_delay_s: 5      # a trace is visible 5 s after its last span ends (export delay)
  metric_delay_s: 0          # a metric sample is visible this long after its timestamp
  levels:                    # cumulative: T2 sees everything T0 and T1 see
    - name: T0
      metrics: [{name_regex: 'http\.server\.request\.duration_(count|sum)', labels: {service.name: edge}}]
    - name: T1
      metrics: [{name_regex: 'jvm\..*'}]
    - name: T2
      trace_hops: true       # per-hop count, mean, p95 and error fraction of visible traces
    - name: T3
      span_attributes: [resilience.degraded, gen_ai.usage.output_tokens]
```

Gauges give their last value, mean and slope over the window. Cumulative counters (OTLP
monotonic sums and histograms, or names ending in `_total`, `_count`, `_sum`, `_bucket`) give
only their rate, because a counter's level grows with the age of the process and would act as
a clock. A histogram's `_sum` and `_count` together also give the mean observation over the
window.

Information yield is reported per tier, relative to the tier before it. The bytes of each
tier come from the telemetry that selects into it.

## `noise`

A noise source is a span whose duration is a random draw from a known law. Usually it is a
model server, or a stub with a configured latency. Declaring one makes the floor exact:

```yaml
noise:
  - span: {service: mock-llm, kind: server}
    latency: {family: lognormal, median_s: 0.8, sigma: 0.6, per_output_token_s: 0.025}
    output_tokens_attribute: gen_ai.usage.output_tokens
    defaults: {output_tokens: 64}
    failure_rate_key: error_rate          # ground-truth key: injected error probability
    extra_latency_key: extra_latency_s    # ground-truth key: injected extra latency
```

Without a noise source, the floor comes only from replicates. Without either, the audit
reports risks and gaps relative to the best rung, without a floor.

## `resilience`

```yaml
resilience:
  entry: {service: llm-gateway, kind: server}           # the guarded service's entry span
  guarded_call: {service: llm-gateway, kind: client}    # the call the breaker protects
  failure_mode: fail_open                               # or fail_closed
  timeout_s: 10
  breaker:                                              # count-based sliding window
    window_size: 20
    failure_rate_threshold: 50
    minimum_calls: 20
    open_duration_s: 10
    half_open_calls: 5
```

Or import the breaker from a Spring Boot `application.yml`:

```yaml
  breaker: {import: resilience4j, file: ../services/gw/src/main/resources/application.yml, instance: rag}
```

Pronoia replays the breaker over the guarded-call outcomes visible in the traces. The replay
gives the resilience-aware predictor its state and failure rate. It gives the oracle the
breaker state.

## `replicates`

```yaml
replicates:
  attribute: pronoia.probe.group     # root-span attribute that marks identical probe requests
```

Requests that share a value of this attribute, and arrive under the same ground-truth setting,
are treated as replicates. Each is scored against the empirical law of the others; the
weighted mean is the **replicate floor**.

## `live`

| Key | Default | |
|---|---|---|
| `refit_every_s` | 60 | refit period |
| `history_s` | 1800 | training window (requests older than this are dropped) |
| `audit_window_s` | 300 | sliding window of the live audit |
| `context_s` | 600 | telemetry kept for features; older telemetry is evicted |
| `min_train` | 100 | requests needed before the first fit |
| `quantiles` | 19 | quantile levels of the latency distribution |
| `predictors` | all | subset of `climatology, persistence, gbm, mlp, resilience` |
| `targets` | all | subset of `latency, mode, outcome` |
| `gbm`, `mlp`, `resilience` | | predictor parameters, e.g. `gbm: {max_iter: 100}` |
| `floor_tolerance` | 0.001 | slack before a significant shortfall below the floor raises an alarm |
