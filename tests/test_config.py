import json
from pathlib import Path

import pytest
import yaml

from logcascade import ConfigError, EmbeddingStage, LLMStage, LogClassifier, RegexStage
from logcascade.template import STARTER_CONFIG

ROOT = Path(__file__).resolve().parent.parent

BASE = {
    "stages": {
        "rules": {"type": "regex", "rules": [{"pattern": "Backup", "label": "System"}]},
        "llm": {"type": "llm", "provider": "ollama", "model": "llama3.2", "labels": ["Error"]},
    },
    "pipeline": ["rules", "llm"],
}


def build(cfg, base_dir=None):
    return LogClassifier.from_dict(cfg, base_dir)


def with_change(path, value):
    cfg = json.loads(json.dumps(BASE))
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return cfg


def test_builds_stages():
    clf = build(BASE)
    assert isinstance(clf.stages["rules"], RegexStage) and isinstance(clf.stages["llm"], LLMStage)
    assert clf.classify("Backup done").stage == "rules"
    assert clf.unclassified_label == "Unclassified"


def test_full_options_and_routes(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "clf.joblib").write_bytes(b"")
    cfg = {
        "version": 1,
        "unclassified_label": "Other",
        "stages": {
            "rules": {
                "type": "regex",
                "rules": [{"pattern": "fail", "label": "Error", "flags": ["IGNORECASE"]}],
            },
            "emb": {"type": "embedding", "classifier": "models/clf.joblib", "threshold": 0.7, "device": "cpu"},
            "llm": {
                "type": "llm",
                "provider": "openai",
                "model": "m",
                "labels": {"Error": "it broke", "Info": None},
                "temperature": 0,
                "max_tokens": 20,
                "timeout": 10,
                "max_retries": 0,
                "retry_delay": 0.5,
                "on_error": "raise",
                "api_key_env": "K",
                "base_url": "http://localhost:1234/v1",
                "max_message_chars": 100,
            },
        },
        "routes": [{"source": ["A", "B"], "pipeline": ["llm"]}, {"source_pattern": "x-.*", "pipeline": ["rules"]}],
    }
    clf = build(cfg, tmp_path)
    assert clf.pipeline == ["rules", "emb", "llm"]
    assert clf.classify("FAIL").name == "Error"
    emb = clf.stages["emb"]
    assert isinstance(emb, EmbeddingStage) and emb.threshold == 0.7
    assert emb._classifier_source == tmp_path / "models" / "clf.joblib"
    llm = clf.stages["llm"]
    assert llm.labels == {"Error": "it broke", "Info": ""} and llm.on_error == "raise"
    assert llm._provider_options["base_url"] == "http://localhost:1234/v1"
    assert clf.pipeline_for("B") == ["llm"] and clf.pipeline_for("x-1") == ["rules"]
    assert clf.classify("nothing", source="x-1").name == "Other"


@pytest.mark.parametrize(
    "path, value, message",
    [
        (["colour"], 1, r"config: unknown key\(s\) colour"),
        (["version"], 2, "unsupported config version"),
        (["stages"], {}, "define at least one stage"),
        (["stages", "rules", "type"], "magic", "stages.rules: type must be one of"),
        (["stages", "rules", "patterns"], [], r"stages.rules: unknown key\(s\) patterns"),
        (["stages", "rules", "rules"], [], "give at least one rule"),
        (["stages", "rules", "rules"], ["Backup"], r"rules\[0\]: must be a mapping"),
        (["stages", "rules", "rules"], [{"pattern": "("}], r"stages.rules.rules\[0\]: missing 'label'"),
        (["stages", "rules", "rules"], [{"pattern": "(", "label": "x"}], r"rules\[0\]: invalid regex"),
        (["stages", "llm", "labels"], "Error", "stages.llm.labels: must be a list of strings"),
        (["stages", "llm", "provider"], "skynet", "stages.llm: unknown LLM provider"),
        (["stages", "llm", "temperature"], "hot", "stages.llm.temperature: must be a number"),
        (["stages", "llm", "max_retries"], True, "stages.llm.max_retries: must be an integer"),
        (["stages", "llm", "on_error"], "explode", "stages.llm: on_error must be"),
        (["pipeline"], ["rules", "ghost"], "unknown stage 'ghost'"),
        (["pipeline"], "rules", "pipeline: must be a list of strings"),
        (["routes"], {"source": "x"}, "routes: must be a list"),
        (["routes"], [{"source": "x"}], r"routes\[0\]: missing 'pipeline'"),
        (["routes"], [{"pipeline": ["llm"]}], r"routes\[0\]: a route needs 'source'"),
        (["routes"], [{"source": "x", "pipeline": ["llm"], "when": 1}], r"routes\[0\]: unknown key"),
        (["unclassified_label"], 5, "unclassified_label: must be a string"),
    ],
)
def test_errors_name_the_key(path, value, message):
    with pytest.raises(ConfigError, match=message):
        build(with_change(path, value))


def test_embedding_classifier_must_exist(tmp_path):
    cfg = {"stages": {"e": {"type": "embedding", "classifier": "missing.joblib"}}}
    with pytest.raises(ConfigError, match="classifier file not found"):
        build(cfg, tmp_path)


def test_from_config_yaml_and_json(tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(BASE))
    (tmp_path / "c.json").write_text(json.dumps(BASE))
    for name in ("c.yaml", "c.json"):
        assert LogClassifier.from_config(tmp_path / name).pipeline == ["rules", "llm"]


def test_from_config_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        LogClassifier.from_config(tmp_path / "nope.yaml")
    (tmp_path / "bad.yaml").write_text("stages: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        LogClassifier.from_config(tmp_path / "bad.yaml")
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="must be a mapping"):
        LogClassifier.from_config(tmp_path / "list.yaml")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ConfigError, match="invalid JSON"):
        LogClassifier.from_config(tmp_path / "bad.json")


def test_starter_config_is_valid(tmp_path):
    path = tmp_path / "logcascade.yaml"
    path.write_text(STARTER_CONFIG)
    clf = LogClassifier.from_config(path)
    assert clf.pipeline == ["rules", "llm"]
    assert clf.classify("User bob logged in").name == "User Action"
    assert clf.classify("Invalid password for root").name == "Security Alert"


def test_crm_example_is_valid():
    clf = LogClassifier.from_config(ROOT / "examples" / "crm" / "logcascade.yaml")
    assert clf.pipeline_for("LegacyCRM") == ["llm"]
    assert clf.classify("Backup completed successfully.").name == "System Notification"
