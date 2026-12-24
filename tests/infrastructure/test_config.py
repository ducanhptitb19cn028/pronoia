import textwrap

import pytest

from pronoia.domain.behaviour import Mode
from pronoia.domain.resilience import BreakerConfig, FailureMode
from pronoia.infrastructure.config import import_resilience4j, load_spec, parse_duration_s

# The breaker block of the ERP testbed's llm-gateway application.yml, verbatim.
SPRING_YML = textwrap.dedent("""
    ai:
      failure-mode: ${AI_FAILURE_MODE:fail_open}
      request-timeout-ms: ${AI_TIMEOUT_MS:10000}
    resilience4j:
      circuitbreaker:
        instances:
          rag:
            sliding-window-type: COUNT_BASED
            sliding-window-size: 20
            failure-rate-threshold: 50
            wait-duration-in-open-state: 10s
            permitted-number-of-calls-in-half-open-state: 5
            register-health-indicator: true
""")


@pytest.mark.parametrize("text,seconds", [("10s", 10.0), ("500ms", 0.5), ("2m", 120.0),
                                          ("PT10S", 10.0), ("PT1M30S", 90.0), ("250", 0.25)])
def test_parse_duration(text, seconds):
    assert parse_duration_s(text) == pytest.approx(seconds)


def test_imports_the_testbed_breaker_with_library_defaults():
    cfg = import_resilience4j(SPRING_YML, "rag")
    assert cfg == BreakerConfig(window_size=20, failure_rate_threshold=50.0, minimum_calls=100,
                                open_duration_s=10.0, half_open_calls=5)
    assert cfg.effective_minimum_calls == 20


def test_instances_inherit_from_their_base_config_and_accept_camel_case():
    yml = textwrap.dedent("""
        resilience4j:
          circuitbreaker:
            configs:
              shared: {slidingWindowSize: 50, minimumNumberOfCalls: 10}
            instances:
              llm: {baseConfig: shared, waitDurationInOpenState: 5000}
    """)
    cfg = import_resilience4j(yml, "llm")
    assert (cfg.window_size, cfg.minimum_calls, cfg.open_duration_s) == (50, 10, 5.0)


def test_rejects_count_unsupported_time_based_windows():
    yml = "resilience4j: {circuitbreaker: {instances: {x: {sliding-window-type: TIME_BASED}}}}"
    with pytest.raises(ValueError, match="TIME_BASED"):
        import_resilience4j(yml, "x")


def test_loads_a_full_spec(tmp_path):
    (tmp_path / "application.yml").write_text(SPRING_YML)
    (tmp_path / "pronoia.yaml").write_text(textwrap.dedent("""
        classes: {attributes: [http.request.method, http.route]}
        tiers:
          window_s: 30
          visibility_delay_s: 5
          levels:
            - {name: T0, metrics: [{name: http_server_requests_seconds_count, labels: {service: api-gateway}}]}
            - {name: T2, trace_hops: true}
            - {name: T3, span_attributes: [resilience.degraded]}
        noise:
          - span: {service: mock-llm, kind: server}
            latency: {family: lognormal, median_s: 0.8, sigma: 0.6, per_output_token_s: 0.025}
        resilience:
          entry: {service: llm-gateway, kind: server}
          guarded_call: {service: llm-gateway, kind: client}
          failure_mode: fail_closed
          timeout_s: 10
          breaker: {import: resilience4j, file: application.yml, instance: rag}
    """))
    spec = load_spec(tmp_path / "pronoia.yaml")
    assert spec.features.tier_names() == ["T0", "T2", "T3"]
    assert spec.noise[0].latency.sigma == 0.6
    assert spec.resilience.breaker.window_size == 20
    assert spec.resilience.failure_mode is FailureMode.FAIL_CLOSED
    assert spec.extractor.extract  # default mode rules applied


def test_custom_mode_rules(tmp_path):
    (tmp_path / "p.yaml").write_text(textwrap.dedent("""
        tiers: {levels: [{name: T0}]}
        modes:
          - {mode: degraded, when: [{scope: any, attribute: fallback, op: eq, value: true}]}
          - {mode: normal}
    """))
    spec = load_spec(tmp_path / "p.yaml")
    assert [r.mode for r in spec.mode_rules] == [Mode.DEGRADED, Mode.NORMAL]


def test_live_and_replicate_sections(tmp_path):
    from pronoia.infrastructure.config import load_live, load_spec
    cfg = tmp_path / "p.yaml"
    cfg.write_text("""
tiers: {levels: [{name: T0}]}
replicates: {attribute: pronoia.probe.group}
live:
  refit_every_s: 30
  history_s: 900
  audit_window_s: 120
  min_train: 40
  quantiles: 9
  predictors: [climatology, gbm]
  gbm: {max_iter: 50}
""", encoding="utf-8")
    assert load_spec(cfg).replicate_attribute == "pronoia.probe.group"
    live = load_live(cfg)
    assert (live.refit_every_s, live.history_s, live.audit_window_s, live.min_train, live.quantile_count) == (30, 900, 120, 40, 9)
    assert live.predictors == ("climatology", "gbm") and live.params["gbm"] == {"max_iter": 50}


def test_live_section_is_optional(tmp_path):
    from pronoia.application.live import LiveConfig
    from pronoia.infrastructure.config import load_live
    cfg = tmp_path / "p.yaml"
    cfg.write_text("tiers: {levels: [{name: T0}]}\n", encoding="utf-8")
    assert load_live(cfg) == LiveConfig()
