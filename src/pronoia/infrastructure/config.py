"""YAML configuration -> AuditSpec, including import of declared resilience configuration.

Resilience4j is imported from a Spring ``application.yml`` (kebab- or camel-case keys,
``configs``/``baseConfig`` inheritance, ``${VAR:default}`` placeholders). Undeclared fields keep
the library's defaults, because that is what the running breaker does.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from pronoia.application.spec import AuditSpec, ResilienceSpec
from pronoia.domain.behaviour import (BehaviourExtractor, ClassKey, Condition, Mode, ModeRule,
                                      default_mode_rules)
from pronoia.domain.noise import LognormalLatency, NoiseDeclaration
from pronoia.domain.resilience import BreakerConfig, FailureMode
from pronoia.domain.telemetry import SpanKind, SpanSelector
from pronoia.domain.tiers import FeatureExtractor, MetricSelector, TierSpec

_PLACEHOLDER = re.compile(r"^\$\{([^:}]+)(?::([^}]*))?\}$")
_ISO = re.compile(r"^PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?$", re.I)
_UNIT = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m|h|d)$", re.I)


def resolve(value: Any, env: Mapping[str, str] | None = None) -> Any:
    env = os.environ if env is None else env
    if isinstance(value, str):
        m = _PLACEHOLDER.match(value.strip())
        if m:
            return env.get(m.group(1), m.group(2) if m.group(2) is not None else "")
    return value


def parse_duration_s(value: Any) -> float:
    """Spring durations: '10s', '500ms', '2m', ISO-8601 'PT10S', or bare milliseconds."""
    text = str(resolve(value)).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text) / 1000.0
    m = _UNIT.match(text)
    if m:
        return float(m.group(1)) * {"ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[m.group(2).lower()]
    m = _ISO.match(text)
    if m and any(m.groups()):
        h, mi, s = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + s
    raise ValueError(f"unrecognised duration: {value!r}")


def _norm(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k.replace("-", "").replace("_", "").lower(): resolve(v) for k, v in (d or {}).items()}


def import_resilience4j(yaml_text: str, instance: str) -> BreakerConfig:
    root = yaml.safe_load(yaml_text) or {}
    cb = (root.get("resilience4j") or {}).get("circuitbreaker") or {}
    configs = {k: _norm(v) for k, v in (cb.get("configs") or {}).items()}
    instances = cb.get("instances") or {}
    if instance not in instances:
        raise KeyError(f"no Resilience4j circuit-breaker instance {instance!r}")
    own = _norm(instances[instance])
    merged = dict(configs.get("default", {}))
    if "baseconfig" in own:
        merged.update(configs.get(str(own["baseconfig"]), {}))
    merged.update(own)
    if str(merged.get("slidingwindowtype", "COUNT_BASED")).upper() != "COUNT_BASED":
        raise ValueError("only COUNT_BASED sliding windows are modelled (got TIME_BASED)")
    d = BreakerConfig()
    return BreakerConfig(
        window_size=int(merged.get("slidingwindowsize", d.window_size)),
        failure_rate_threshold=float(merged.get("failureratethreshold", d.failure_rate_threshold)),
        minimum_calls=int(merged.get("minimumnumberofcalls", d.minimum_calls)),
        open_duration_s=(parse_duration_s(merged["waitdurationinopenstate"])
                         if "waitdurationinopenstate" in merged else d.open_duration_s),
        half_open_calls=int(merged.get("permittednumberofcallsinhalfopenstate", d.half_open_calls)),
    )


def _selector(d: Mapping[str, Any] | None) -> SpanSelector:
    d = d or {}
    kind = d.get("kind")
    return SpanSelector(service=d.get("service"), kind=SpanKind(kind) if kind else None,
                        name=d.get("name"), attributes=d.get("attributes") or {})


def _mode_rules(items: list | None) -> tuple[ModeRule, ...]:
    if not items:
        return default_mode_rules()
    return tuple(ModeRule(Mode(r["mode"]), tuple(
        Condition(c.get("scope", "any"), c["attribute"], c.get("op", "eq"), c.get("value"))
        for c in r.get("when", []))) for r in items)


def _tiers(d: Mapping[str, Any]) -> FeatureExtractor:
    levels = []
    for t in d.get("levels", []):
        levels.append(TierSpec(
            name=t["name"],
            metrics=tuple(MetricSelector(m.get("name"), m.get("labels") or {}, m.get("name_regex"))
                          for m in t.get("metrics", [])),
            trace_hops=bool(t.get("trace_hops", False)),
            span_attributes=tuple(t.get("span_attributes", [])),
        ))
    return FeatureExtractor(levels, window_s=float(d.get("window_s", 30.0)),
                            visibility_delay_s=float(d.get("visibility_delay_s", 5.0)),
                            metric_delay_s=float(d.get("metric_delay_s", 0.0)))


def _noise(items: list | None) -> tuple[NoiseDeclaration, ...]:
    out = []
    for n in items or []:
        lat = n["latency"]
        if lat.get("family", "lognormal") != "lognormal":
            raise ValueError("only lognormal noise is supported")
        out.append(NoiseDeclaration(
            selector=_selector(n.get("span")),
            latency=LognormalLatency(float(lat["median_s"]), float(lat["sigma"]),
                                     float(lat.get("per_output_token_s", 0.0))),
            output_tokens_attribute=n.get("output_tokens_attribute", "gen_ai.usage.output_tokens"),
            failure_rate_key=n.get("failure_rate_key", "error_rate"),
            extra_latency_key=n.get("extra_latency_key", "extra_latency_s"),
            defaults=n.get("defaults") or {},
        ))
    return tuple(out)


def _resilience(d: Mapping[str, Any] | None, base: Path) -> ResilienceSpec | None:
    if not d:
        return None
    b = d.get("breaker") or {}
    if b.get("import") == "resilience4j":
        breaker = import_resilience4j((base / b["file"]).read_text(encoding="utf-8"), b["instance"])
    else:
        breaker = BreakerConfig(**{k: v for k, v in b.items() if k in BreakerConfig.__dataclass_fields__})
    return ResilienceSpec(
        entry=_selector(d.get("entry")),
        guarded_call=_selector(d.get("guarded_call")),
        breaker=breaker,
        failure_mode=FailureMode(str(resolve(d.get("failure_mode", "fail_open")))),
        timeout_s=float(resolve(d.get("timeout_s", 10.0))),
        source_tier=d.get("source_tier"),
    )


def load_spec(path: str | Path) -> AuditSpec:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules = _mode_rules(cfg.get("modes"))
    classes = cfg.get("classes") or {}
    extractor = BehaviourExtractor(ClassKey(tuple(classes.get("attributes", ("http.request.method", "http.route")))), rules,
                                   frozenset(classes.get("completion") or ()))
    return AuditSpec(
        extractor=extractor,
        features=_tiers(cfg.get("tiers") or {}),
        noise=_noise(cfg.get("noise")),
        resilience=_resilience(cfg.get("resilience"), path.parent),
        outcome_from_mode=bool(cfg.get("outcome_from_mode", False)),
        mode_rules=rules,
        replicate_attribute=(cfg.get("replicates") or {}).get("attribute"),
    )


def live_config(d: Mapping[str, Any] | None):
    """The ``live:`` section; every key is optional."""
    from pronoia.application.live import LiveConfig
    d = d or {}
    kw: dict[str, Any] = {}
    for key in ("refit_every_s", "history_s", "audit_window_s", "context_s", "floor_tolerance"):
        if key in d:
            kw[key] = float(d[key])
    for key in ("min_train", "keep_versions"):
        if key in d:
            kw[key] = int(d[key])
    if "quantiles" in d:
        kw["quantile_count"] = int(d["quantiles"])
    if "predictors" in d:
        kw["predictors"] = tuple(d["predictors"])
    if "targets" in d:
        kw["targets"] = tuple(d["targets"])
    params = {k: dict(d[k]) for k in ("gbm", "mlp", "resilience") if d.get(k)}
    if params:
        kw["params"] = params
    return LiveConfig(**kw)


def load_live(path: str | Path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return live_config(cfg.get("live"))
