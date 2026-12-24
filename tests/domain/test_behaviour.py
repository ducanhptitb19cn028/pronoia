import pytest

from pronoia.domain.behaviour import (BehaviourExtractor, ClassKey, Condition, Mode, ModeRule,
                                      default_mode_rules)
from pronoia.domain.telemetry import SpanKind, Trace
from tests.conftest import make_span, nl_lookup_trace


def extractor():
    return BehaviourExtractor(ClassKey(("http.request.method", "http.route")), default_mode_rules())


def test_root_is_the_span_whose_parent_is_not_in_the_trace():
    t = nl_lookup_trace()
    assert t.root().span_id == "root"


def test_class_comes_from_root_attributes():
    b = extractor().extract(nl_lookup_trace())
    assert b.request_class == "POST /api/orders/nl-lookup"


def test_class_falls_back_to_the_root_span_name():
    t = Trace("t", (make_span("t", "r", None, name="GET /health"),))
    assert extractor().extract(t).request_class == "GET /health"


def test_latency_and_arrival_come_from_the_root_span():
    b = extractor().extract(nl_lookup_trace(start_s=10.0, ai_s=2.0, upstream_s=0.3))
    assert b.arrival_s == pytest.approx(10.0)
    assert b.latency_s == pytest.approx(2.35)


@pytest.mark.parametrize("kwargs,mode", [
    ({}, Mode.NORMAL),
    ({"degraded": True, "guarded_call": False}, Mode.DEGRADED),
    ({"status": 503}, Mode.REJECTED),
    ({"status": 503, "degraded": True}, Mode.REJECTED),   # first matching rule wins
])
def test_default_mode_rules(kwargs, mode):
    assert extractor().extract(nl_lookup_trace(**kwargs)).mode is mode


def test_timeout_is_read_from_the_error_type_of_the_root_span():
    root = make_span("t", "r", None, kind=SpanKind.SERVER, error=True,
                     **{"error.type": "java.net.SocketTimeoutException"})
    assert extractor().extract(Trace("t", (root,))).mode is Mode.TIMEOUT


def test_custom_rules_can_match_any_span():
    rules = (ModeRule(Mode.DEGRADED, (Condition("any", "fallback", "eq", True),)), ModeRule(Mode.NORMAL))
    t = Trace("t", (make_span("t", "r", None), make_span("t", "c", "r", fallback=True)))
    assert BehaviourExtractor(ClassKey(()), rules).extract(t).mode is Mode.DEGRADED


def test_outcome_is_unknown_until_labelled():
    b = extractor().extract(nl_lookup_trace())
    assert b.outcome is None
    assert b.with_outcome(True).outcome is True


def test_asynchronous_classes_take_their_latency_to_completion():
    """An async submit returns at once; the work it started ends later in the same trace."""
    submit = make_span("t", "root", None, name="POST", start_s=10.0, end_s=10.05,
                       http__request__method="POST", http__route="/assist/async")
    worker = make_span("t", "w", "root", service="rag-worker", kind=SpanKind.CONSUMER, start_s=10.2, end_s=13.0)
    t = Trace("t", (submit, worker))
    plain = extractor().extract(t)
    assert plain.latency_s == pytest.approx(0.05)
    asynchronous = BehaviourExtractor(ClassKey(("http.request.method", "http.route")), default_mode_rules(),
                                      completion_classes=frozenset({"POST /assist/async"}))
    assert asynchronous.extract(t).latency_s == pytest.approx(3.0)
    assert asynchronous.extract(nl_lookup_trace(start_s=10.0, ai_s=2.0, upstream_s=0.3)).latency_s == pytest.approx(2.35)


def test_completion_classes_are_read_from_the_config(tmp_path):
    from pronoia.infrastructure.config import load_spec
    cfg = tmp_path / "p.yaml"
    cfg.write_text("classes: {attributes: [http.route], completion: [/assist/async]}\ntiers: {levels: [{name: T0}]}\n",
                   encoding="utf-8")
    assert load_spec(cfg).extractor.completion_classes == frozenset({"/assist/async"})
