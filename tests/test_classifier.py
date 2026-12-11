from typing import Optional

import pytest

from logcascade import ConfigError, Label, LogClassifier, RegexStage, Stage, compile_route


class Recorder(Stage):
    """Answers with a fixed label for messages containing `word`; records calls."""

    def __init__(self, word: str, label: str) -> None:
        self.word, self.label, self.batches = word, label, []

    def classify(self, message: str) -> Optional[Label]:
        return self._label(self.label, 0.9) if self.word in message else None

    def classify_batch(self, messages):
        self.batches.append(list(messages))
        return super().classify_batch(messages)


def make():
    rules = Recorder("backup", "System")
    model = Recorder("error", "Error")
    llm = Recorder("deprecated", "Deprecation")
    clf = LogClassifier(
        stages={"rules": rules, "model": model, "llm": llm},
        pipeline=["rules", "model"],
        routes=[compile_route(["llm"], sources="Legacy"), compile_route(["rules"], source_pattern="pay-.*")],
    )
    return clf, rules, model, llm


def test_cascade_stops_at_first_answer():
    clf, *_ = make()
    assert clf.classify("backup error") == Label("System", "rules", 0.9)
    assert clf.classify("an error") == Label("Error", "model", 0.9)


def test_unclassified_when_no_stage_answers():
    clf, *_ = make()
    label = clf.classify("hello")
    assert label == Label("Unclassified") and not label.classified and str(label) == "Unclassified"


def test_custom_unclassified_label():
    clf = LogClassifier({"r": RegexStage([("x", "X")])}, unclassified_label="Other")
    assert clf.classify("y").name == "Other"


def test_routes_by_exact_source_and_pattern():
    clf, *_ = make()
    assert clf.pipeline_for("Legacy") == ["llm"]
    assert clf.pipeline_for("pay-eu") == ["rules"]
    assert clf.pipeline_for("pay") == ["rules", "model"]  # pattern must match fully
    assert clf.pipeline_for(None) == ["rules", "model"]
    assert clf.classify("backup is deprecated", source="Legacy").stage == "llm"


def test_batch_equals_single_and_batches_per_stage():
    clf, rules, model, llm = make()
    messages = ["backup", "error", "deprecated", "nothing", "error again"]
    sources = [None, "x", "Legacy", None, "pay-1"]
    expected = [clf.classify(m, source=s) for m, s in zip(messages, sources)]
    for stage in (rules, model, llm):
        stage.batches.clear()

    assert clf.classify_batch(messages, sources) == expected
    # each stage was called once, with only the messages that reached it
    assert rules.batches == [["backup", "error", "nothing", "error again"]]
    assert model.batches == [["error", "nothing"]]
    assert llm.batches == [["deprecated"]]


def test_batch_without_sources_and_length_mismatch():
    clf, *_ = make()
    assert [label.name for label in clf.classify_batch(["backup", "x"])] == ["System", "Unclassified"]
    assert clf.classify_batch([]) == []
    with pytest.raises(ValueError, match="2 messages but 1 sources"):
        clf.classify_batch(["a", "b"], ["s"])


def test_default_pipeline_is_all_stages_in_order():
    clf = LogClassifier({"b": RegexStage([("x", "X")]), "a": RegexStage([("y", "Y")])})
    assert clf.pipeline == ["b", "a"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"stages": {}}, "at least one stage"),
        ({"stages": {"r": object()}}, "not a logcascade Stage"),
        ({"stages": {"r": RegexStage([])}, "pipeline": ["nope"]}, "unknown stage 'nope'"),
        ({"stages": {"r": RegexStage([])}, "pipeline": []}, "pipeline is empty"),
        (
            {"stages": {"r": RegexStage([])}, "routes": [compile_route(["zz"], sources="s")]},
            r"routes\[0\].pipeline uses unknown stage",
        ),
    ],
)
def test_invalid_construction(kwargs, message):
    with pytest.raises(ConfigError, match=message):
        LogClassifier(**kwargs)


def test_route_needs_a_matcher_and_valid_pattern():
    with pytest.raises(ConfigError, match="needs 'source'"):
        compile_route(["r"])
    with pytest.raises(ConfigError, match="invalid source_pattern"):
        compile_route(["r"], source_pattern="(")
