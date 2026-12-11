"""Build a :class:`~logcascade.LogClassifier` from a YAML or JSON config.

See ``docs/configuration.md`` for the full format. Validation is strict:
unknown keys are rejected so typos surface immediately, and every error names
the key it is about, e.g. ``stages.llm.on_error``.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Union

from .classifier import DEFAULT_UNCLASSIFIED, LogClassifier, Route, compile_route
from .errors import ConfigError
from .stages import EmbeddingStage, LLMStage, RegexStage, Rule, Stage

SUPPORTED_VERSIONS = (1,)

_TOP_KEYS = {"version", "unclassified_label", "stages", "pipeline", "routes"}
_STAGE_KEYS = {
    "regex": {"type", "rules"},
    "embedding": {"type", "classifier", "model", "threshold", "device"},
    "llm": {
        "type",
        "provider",
        "model",
        "labels",
        "prompt",
        "system",
        "max_retries",
        "retry_delay",
        "on_error",
        "max_message_chars",
        "temperature",
        "max_tokens",
        "timeout",
        "api_key_env",
        "base_url",
    },
}
_RULE_KEYS = {"pattern", "label", "flags"}
_ROUTE_KEYS = {"source", "source_pattern", "pipeline"}


def load_config(path: Union[str, Path]) -> LogClassifier:
    """Read a config file and build the classifier it describes."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    return build_classifier(parse_config_text(text, path.suffix), path.resolve().parent)


def parse_config_text(text: str, suffix: str = ".yaml") -> Mapping[str, Any]:
    """Parse YAML (or JSON, by ``suffix``) config text into a mapping."""
    if suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON: {exc}") from None
    else:
        import yaml

        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML: {exc}") from None
    if not isinstance(data, Mapping):
        raise ConfigError("the config must be a mapping with a 'stages' key")
    return data


def build_classifier(config: Mapping[str, Any], base_dir: Path) -> LogClassifier:
    """Validate a parsed config and build the classifier."""
    _check_keys(config, _TOP_KEYS, "config")
    version = config.get("version", 1)
    if version not in SUPPORTED_VERSIONS:
        raise ConfigError(f"version: unsupported config version {version!r}; this release reads 1")

    unclassified = _get(config, "unclassified_label", str, "config", DEFAULT_UNCLASSIFIED)
    stages_cfg = config.get("stages")
    if not isinstance(stages_cfg, Mapping) or not stages_cfg:
        raise ConfigError("stages: define at least one stage")

    stages: Dict[str, Stage] = {}
    for name, stage_cfg in stages_cfg.items():
        where = f"stages.{name}"
        if not isinstance(name, str) or not name:
            raise ConfigError(f"{where}: stage names must be non-empty strings")
        if not isinstance(stage_cfg, Mapping):
            raise ConfigError(f"{where}: must be a mapping")
        with _at(where):
            stages[name] = _build_stage(stage_cfg, where, base_dir)

    pipeline = config.get("pipeline")
    if pipeline is not None:
        pipeline = _str_list(pipeline, "pipeline")

    routes: List[Route] = []
    raw_routes = config.get("routes") or []
    if not isinstance(raw_routes, list):
        raise ConfigError("routes: must be a list")
    for index, route_cfg in enumerate(raw_routes):
        where = f"routes[{index}]"
        if not isinstance(route_cfg, Mapping):
            raise ConfigError(f"{where}: must be a mapping")
        _check_keys(route_cfg, _ROUTE_KEYS, where)
        if "pipeline" not in route_cfg:
            raise ConfigError(f"{where}: missing 'pipeline'")
        source = route_cfg.get("source")
        if source is not None and not isinstance(source, str):
            source = _str_list(source, f"{where}.source")
        with _at(where):
            routes.append(
                compile_route(
                    _str_list(route_cfg["pipeline"], f"{where}.pipeline"),
                    source,
                    _get(route_cfg, "source_pattern", str, where),
                )
            )

    return LogClassifier(stages=stages, pipeline=pipeline, routes=routes, unclassified_label=unclassified)


def _build_stage(cfg: Mapping[str, Any], where: str, base_dir: Path) -> Stage:
    kind = cfg.get("type")
    if kind not in _STAGE_KEYS:
        raise ConfigError(f"type must be one of {', '.join(sorted(_STAGE_KEYS))}, got {kind!r}")
    _check_keys(cfg, _STAGE_KEYS[kind], where)

    if kind == "regex":
        rules_cfg = cfg.get("rules")
        if not isinstance(rules_cfg, list) or not rules_cfg:
            raise ConfigError("rules: give at least one rule")
        rules = []
        for index, rule_cfg in enumerate(rules_cfg):
            rule_where = f"{where}.rules[{index}]"
            if not isinstance(rule_cfg, Mapping):
                raise ConfigError(f"{rule_where}: must be a mapping with 'pattern' and 'label'")
            _check_keys(rule_cfg, _RULE_KEYS, rule_where)
            pattern = _require(rule_cfg, "pattern", str, rule_where)
            label = _require(rule_cfg, "label", str, rule_where)
            flags = _str_list(rule_cfg.get("flags", []), f"{rule_where}.flags", allow_empty=True)
            with _at(rule_where):
                rules.append(Rule.compile(pattern, label, flags))
        return RegexStage(rules)

    if kind == "embedding":
        classifier = base_dir / _require(cfg, "classifier", str, where)
        if not classifier.is_file():
            raise ConfigError(f"classifier file not found: {classifier}")
        kwargs: Dict[str, Any] = {"classifier": classifier}
        _copy(cfg, kwargs, "model", str, where)
        _copy(cfg, kwargs, "threshold", (int, float), where)
        _copy(cfg, kwargs, "device", str, where)
        return EmbeddingStage(**kwargs)

    # llm
    labels = cfg.get("labels")
    if isinstance(labels, Mapping):
        labels = {str(k): str(v or "") for k, v in labels.items()}
    else:
        labels = _str_list(labels, f"{where}.labels")
    kwargs = {"labels": labels, "provider": _require(cfg, "provider", str, where)}
    _copy(cfg, kwargs, "model", str, where)
    _copy(cfg, kwargs, "prompt", str, where)
    _copy(cfg, kwargs, "system", str, where)
    _copy(cfg, kwargs, "max_retries", int, where)
    _copy(cfg, kwargs, "retry_delay", (int, float), where)
    _copy(cfg, kwargs, "on_error", str, where)
    _copy(cfg, kwargs, "max_message_chars", int, where)
    _copy(cfg, kwargs, "temperature", (int, float), where)
    _copy(cfg, kwargs, "max_tokens", int, where)
    _copy(cfg, kwargs, "timeout", (int, float), where)
    _copy(cfg, kwargs, "api_key_env", str, where)
    _copy(cfg, kwargs, "base_url", str, where)
    return LLMStage(**kwargs)


# -- helpers ---------------------------------------------------------------


@contextmanager
def _at(where: str) -> Iterator[None]:
    """Prefix any ConfigError raised inside the block with the key it is about."""
    try:
        yield
    except ConfigError as exc:
        message = str(exc)
        if not message.startswith(where):
            message = f"{where}: {message}"
        raise ConfigError(message) from None


def _check_keys(cfg: Mapping[str, Any], allowed: set, where: str) -> None:
    unknown = sorted(str(k) for k in cfg if k not in allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")


def _type_name(expected: Any) -> str:
    if isinstance(expected, tuple):
        return "a number"
    return {str: "a string", int: "an integer", float: "a number"}.get(expected, str(expected))


def _valid(value: Any, expected: Any) -> bool:
    if isinstance(value, bool) and expected is not bool:
        return False  # YAML `yes` must not pass as a number
    return isinstance(value, expected)


def _get(cfg: Mapping[str, Any], key: str, expected: Any, where: str, default: Any = None) -> Any:
    if key not in cfg or cfg[key] is None:
        return default
    value = cfg[key]
    if not _valid(value, expected):
        raise ConfigError(f"{where}.{key}: must be {_type_name(expected)}, got {value!r}")
    return value


def _require(cfg: Mapping[str, Any], key: str, expected: Any, where: str) -> Any:
    if key not in cfg or cfg[key] is None:
        raise ConfigError(f"{where}: missing '{key}'")
    return _get(cfg, key, expected, where)


def _copy(cfg: Mapping[str, Any], kwargs: Dict[str, Any], key: str, expected: Any, where: str) -> None:
    value = _get(cfg, key, expected, where)
    if value is not None:
        kwargs[key] = value


def _str_list(value: Any, where: str, allow_empty: bool = False) -> List[str]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where}: must be a list of strings")
    if not value and not allow_empty:
        raise ConfigError(f"{where}: must not be empty")
    return list(value)
