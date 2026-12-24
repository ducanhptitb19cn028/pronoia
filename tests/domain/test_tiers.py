import math

import pytest

from pronoia.domain.telemetry import MetricSample, Trace
from pronoia.domain.tiers import FeatureExtractor, MetricSelector, TierSpec
from tests.conftest import make_span, nl_lookup_trace

TIERS = (
    TierSpec("T0", metrics=(MetricSelector("http_server_requests", {"service": "api-gateway"}),)),
    TierSpec("T1", metrics=(MetricSelector("http_server_requests"),)),
    TierSpec("T2", trace_hops=True),
    TierSpec("T3", span_attributes=("gen_ai.usage.output_tokens", "resilience.degraded")),
)


def fx():
    return FeatureExtractor(TIERS, window_s=30.0, visibility_delay_s=5.0)


def test_a_trace_is_invisible_until_its_export_delay_has_passed():
    late = nl_lookup_trace("late", start_s=90.0, ai_s=2.0)     # ends ~92.35, visible at ~97.35
    early = nl_lookup_trace("early", start_s=80.0, ai_s=2.0)   # ends ~82.35, visible at ~87.35
    feats = fx().features(95.0, metrics=[], traces=[late, early])
    assert feats["T2:hop:mock-llm/POST /v1/completions:count"] == 1


def test_traces_older_than_the_window_are_ignored():
    old = nl_lookup_trace("old", start_s=10.0)
    feats = fx().features(95.0, metrics=[], traces=[old])
    assert "T2:hop:mock-llm/POST /v1/completions:count" not in feats


def test_metric_features_use_the_last_value_before_admission():
    m = [MetricSample("http_server_requests", {"service": "api-gateway"}, 80.0, 1.0),
         MetricSample("http_server_requests", {"service": "api-gateway"}, 90.0, 3.0),
         MetricSample("http_server_requests", {"service": "api-gateway"}, 96.0, 9.0)]
    feats = fx().features(95.0, metrics=m, traces=[])
    assert feats["T0:metric:http_server_requests{service=api-gateway}:last"] == 3.0
    assert feats["T0:metric:http_server_requests{service=api-gateway}:mean"] == 2.0


def test_a_series_belongs_to_the_first_tier_that_selects_it():
    m = [MetricSample("http_server_requests", {"service": "api-gateway"}, 90.0, 3.0),
         MetricSample("http_server_requests", {"service": "order"}, 90.0, 5.0)]
    feats = fx().features(95.0, metrics=m, traces=[])
    assert "T0:metric:http_server_requests{service=api-gateway}:last" in feats
    assert "T1:metric:http_server_requests{service=api-gateway}:last" not in feats
    assert feats["T1:metric:http_server_requests{service=order}:last"] == 5.0


def test_span_attribute_features_summarise_recent_values():
    a = nl_lookup_trace("a", start_s=70.0, tokens=60)
    b = nl_lookup_trace("b", start_s=75.0, tokens=40, degraded=True)
    feats = fx().features(95.0, metrics=[], traces=[a, b])
    assert feats["T3:attr:gen_ai.usage.output_tokens:mean"] == 50.0
    assert feats["T3:attr:gen_ai.usage.output_tokens:last"] == 40.0
    assert feats["T3:attr:resilience.degraded:frac"] == 0.5


def test_columns_up_to_a_tier_include_all_lower_tiers():
    cols = ["T0:a", "T1:b", "T2:c", "T3:d", "req:class"]
    assert fx().columns_up_to("T1", cols) == ["T0:a", "T1:b", "req:class"]


def test_window_slope_turns_cumulative_counters_into_rates():
    m = [MetricSample("http_server_requests", {"service": "api-gateway"}, 70.0, 10.0),
         MetricSample("http_server_requests", {"service": "api-gateway"}, 90.0, 30.0)]
    feats = fx().features(95.0, metrics=m, traces=[])
    assert feats["T0:metric:http_server_requests{service=api-gateway}:slope"] == 1.0


# -- cumulative counters: rates, never levels (a level is a clock) --------------------------------
def _counter(name, values, t0=70.0, step=10.0, **labels):
    return [MetricSample(name, {"service": "api-gateway", **labels}, t0 + i * step, v, monotonic=True)
            for i, v in enumerate(values)]


def test_counters_contribute_rates_not_levels():
    feats = fx().features(95.0, metrics=_counter("http_server_requests", [100.0, 110.0, 130.0]), traces=[])
    key = "T0:metric:http_server_requests{service=api-gateway}"
    assert feats[f"{key}:rate"] == 1.5
    assert f"{key}:last" not in feats and f"{key}:mean" not in feats


def test_counter_features_do_not_depend_on_the_counter_offset():
    a = fx().features(95.0, metrics=_counter("http_server_requests", [100.0, 110.0, 130.0]), traces=[])
    b = fx().features(95.0, metrics=_counter("http_server_requests", [1e6 + 100, 1e6 + 110, 1e6 + 130]), traces=[])
    assert a == b


def test_counter_resets_count_from_zero():
    feats = fx().features(95.0, metrics=_counter("http_server_requests", [100.0, 5.0, 15.0]), traces=[])
    assert feats["T0:metric:http_server_requests{service=api-gateway}:rate"] == 0.75


def test_names_of_cumulative_series_mark_them_as_counters():
    m = [MetricSample("http_server_requests_total", {"service": "api-gateway"}, 70.0 + 10 * i, v)
         for i, v in enumerate([100.0, 110.0, 130.0])]
    extractor = FeatureExtractor([TierSpec("T0", metrics=(MetricSelector(name_regex="http_server_requests_total"),))],
                                 window_s=30.0)
    feats = extractor.features(95.0, metrics=m, traces=[])
    assert set(feats) == {"T0:metric:http_server_requests_total{service=api-gateway}:rate"}


def test_histogram_sum_and_count_give_the_mean_over_the_window():
    extractor = FeatureExtractor([TierSpec("T0", metrics=(MetricSelector(name_regex="d_(sum|count)"),))], window_s=30.0)
    m = _counter("d_sum", [10.0, 12.0, 16.0]) + _counter("d_count", [100.0, 110.0, 130.0])
    feats = extractor.features(95.0, metrics=m, traces=[])
    assert feats["T0:metric:d{service=api-gateway}:window_mean"] == 0.2
