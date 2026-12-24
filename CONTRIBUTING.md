# Contributing

Thank you for helping. Pronoia is small on purpose; please keep changes focused.

## Set-up

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,otlp-proto]"
pytest -q
```

## How the code is organised

| Layer | Holds | Rule |
|---|---|---|
| `domain/` | telemetry types, behaviour, scoring, breaker, noise, oracle, tiers, audit, ledger | pure Python, no I/O |
| `application/` | dataset building, the model set, offline audit, live analyser | use cases; no HTTP, no files |
| `predictors/` | climatology, persistence, gbm, mlp, resilience-aware | `fit(X, y, groups, columns)` and `predict_quantiles` / `predict_proba` |
| `infrastructure/` | OTLP parsing and writing, config, HTTP API, run directories, reports | adapters |

## Rules that keep the audit honest

1. **Test first.** Write a failing test, make it pass, then refactor. A pull request without a
   test for new behaviour will be asked for one.
2. **No look-ahead.** A feature for a request admitted at *t* may use only telemetry visible
   before *t*. Add a test whenever you add a feature.
3. **Realised facts stay out of predictions.** `meta:` columns are masked before every
   prediction; never route them around the mask.
4. **The floor is a bound.** If a change makes a predictor beat the floor, it is a bug until
   proven otherwise.
5. **Read only OTLP and conventions.** Anything system-specific belongs in the configuration,
   not in code.

## Adding a predictor

Implement the predictor interface in `predictors/`. Then register it in
`application/models.py` (`_plan` decides which columns it may read on each tier). Add a
unit test, and an audit test that shows it never violates the floor.
