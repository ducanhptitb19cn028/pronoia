# Pronoia design

## Boundaries

Pronoia couples to a system through three things only:

1. **OTLP**: traces and metrics forwarded by an OpenTelemetry Collector, or files written by
   the Collector's `file` exporter.
2. **Semantic conventions**: HTTP (`http.route`, `http.response.status_code`), errors
   (`error.type`), GenAI (`gen_ai.usage.output_tokens`), and the proposed `resilience.*`
   attributes in `semconv/registry/`.
3. **Declarations**: one YAML file covering classes, mode rules, tiers, optional noise, and
   optional resilience configuration.

It never imports application code. That is what lets the same audit run unchanged on a system
its authors did not write.

## Layers (hexagonal)

```
src/pronoia/
  domain/          pure, no I/O
    telemetry      Span, Trace, MetricSample, SpanSelector
    behaviour      Mode, Behaviour, ClassKey, ModeRule, BehaviourExtractor
    scoring        CRPS (samples, quantiles, closed-form lognormal), log-loss, entropy
    noise          LognormalLatency, NoiseDeclaration
    oracle         hindsight oracle: latency draws, mode distribution, oracle quantiles
    resilience     BreakerConfig, CircuitBreaker (Resilience4j count-based semantics), FailureMode
    tiers          TierSpec, FeatureExtractor (leakage-safe windows)
    ground_truth   Schedule (piecewise-constant experimenter settings)
    audit          decompose (floor / telemetry gap / model gap / η), information_yield,
                   significance test for floor violations
    replicate      replicate floor estimate from identical probe requests
    prequential    Ledger: windowed prequential scores per model version
  application/     use cases
    spec           AuditSpec, ResilienceSpec
    dataset        build_dataset / features_at: one row per request, tiered features,
                   recent-class (pst:) features, breaker replay (res:), realised facts (meta:)
    models         ModelSet: which predictor reads which columns on which tier
    run_audit      held-out evaluation (leave-one-run-out) and the audit report
    live           LiveAnalyzer (step, predict, snapshot, prometheus) and replay_live
  predictors/      climatology, persistence, gbm, mlp (NumPy), resilience_aware
  infrastructure/  adapters
    otlp_json      OTLP/JSON and Tempo JSON <-> domain
    config         YAML -> AuditSpec and LiveConfig; Resilience4j import
    api            FastAPI: OTLP/HTTP ingest, labels, ground truth, live loop,
                   /v1/predict, /v1/audit/live, /metrics, /v1/audit
    rundir         run directories (read and write)
    report         strict JSON and the summary table
  simulate         synthetic runs with known noise (demo and tests)
  cli              serve | audit | replay | demo
```

## Real time

The live analyser keeps one model set per version. Each step does four things:

1. It builds rows for the traces that became final since the last step. A trace is final
   `decision_wait_s` after its last span arrived.
2. It scores each new row with every version fitted *before that request arrived*
   (prequential evaluation). It adds the scores, the per-class baseline and the oracle score
   to a ledger.
3. It refits when `refit_every_s` has passed and at least `min_train` requests are in the
   history window.
4. It refreshes the per-class predictions served by `/v1/predict` and `/metrics`.

The live audit is the ledger's decomposition over the last `audit_window_s` seconds. To
reproduce a live session offline, use `pronoia replay`: it runs the same analyser over a
recorded run on a virtual clock and writes one snapshot per tick.

## The bound, and when it holds

Let Λ be every latent quantity except the random draws ε of the declared noise. If ε is
independent of Λ and of all telemetry, the oracle law(Y | Λ) has expected score no greater than
that of any predictor on any tier. A proper score's Bayes risk cannot rise when information is
added. Pronoia's oracle:

- **Latency**: scores the realised draws of the declared spans against the quantiles of the
  declared law. It also knows the realised mode, which only lowers its score.
- **Mode**: if the guarded call did not happen, the fallback is certain. Otherwise
  q = p(t) + (1 − p(t)) · P(draw > timeout − upstream), with the injected error rate p(t) taken
  from ground truth. Modes that the declared noise cannot cause are treated as known.
- **Outcome** (when `outcome_from_mode`): wrong exactly when the guarded call failed.

The floor counts only the declared noise as irreducible, so it is conservative. The true floor
is higher. The replicate estimate (identical probe requests, scored leave-one-out against each
other under the same setting) brackets it from above. A predictor beats the floor only by
chance, so an alarm is raised only for a significant shortfall: the mean paired difference
(score − oracle) is below −tolerance, z < −3, and n ≥ 30.

## Leakage rules

- Metric sample at time s is visible at s + `metric_delay_s`.
- A trace is visible at its last span's end + `visibility_delay_s` (5 s, the default batch
  span processor delay).
- `req:` columns are attributes of the request itself; `meta:` columns are realised facts and
  are never predictor input; `res:` columns are the compiled breaker and are read only by the
  resilience-aware predictor.

## Roadmap

1. Time-based sliding windows and the other Resilience4j breaker variants; retries and bulkheads.
2. Replay fidelity check against a breaker event log.
3. Export of `pronoia.*` metrics over OTLP, in addition to Prometheus.
4. A probe scheduler that sends identical requests on a declared schedule.
5. A Go Collector connector that extracts behaviour records at the edge to cut bytes shipped.
6. Propose `resilience.*` upstream as a semantic convention.
