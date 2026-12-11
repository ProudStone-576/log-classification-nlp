import pytest

from logcascade import ConfigError, Label, RegexStage, Rule


def test_first_matching_rule_wins():
    stage = RegexStage([(r"logged in", "User Action"), (r"logged", "Other")])
    stage.name = "rules"
    assert stage.classify("User 5 logged in") == Label("User Action", "rules", 1.0)


def test_no_match_passes_on():
    assert RegexStage([(r"^Backup", "System")]).classify("nothing here") is None


def test_search_matches_anywhere_unless_anchored():
    stage = RegexStage([(r"^Backup", "System")])
    assert stage.classify("Backup done") is not None
    assert stage.classify("Late Backup done") is None


def test_flags():
    rule = Rule.compile("failed login", "Security", ["ignorecase"])
    assert RegexStage([rule]).classify("FAILED LOGIN for root").name == "Security"


def test_bad_flag_and_bad_pattern():
    with pytest.raises(ConfigError, match="unknown regex flag"):
        Rule.compile("x", "y", ["NOPE"])
    with pytest.raises(ConfigError, match="invalid regex"):
        Rule.compile("(unclosed", "y")


def test_batch_matches_single():
    stage = RegexStage([("a", "A"), ("b", "B")])
    messages = ["a", "b", "c"]
    assert stage.classify_batch(messages) == [stage.classify(m) for m in messages]
