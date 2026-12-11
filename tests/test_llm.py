import pytest

from logcascade import ConfigError, Label, LLMStage, StageError

from conftest import FakeProvider


def stage(*replies, **kwargs):
    kwargs.setdefault("retry_delay", 0)
    s = LLMStage(["Workflow Error", "Deprecation Warning"], provider=FakeProvider(*replies), **kwargs)
    s.name = "llm"
    return s


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("<category>Workflow Error</category>", "Workflow Error"),
        ("<CATEGORY> deprecation warning </CATEGORY>", "Deprecation Warning"),
        ("<category>(2) Deprecation Warning</category>", "Deprecation Warning"),
        ('<category>"Workflow Error".</category>', "Workflow Error"),
        (
            "<think>maybe <category>Deprecation Warning</category>?</think><category>Workflow Error</category>",
            "Workflow Error",
        ),
        ("Workflow Error", "Workflow Error"),  # bare answer without tags
        ("<category>Unclassified</category>", None),
        ("<category>Security Alert</category>", None),  # not an allowed label
        ("I am not sure", None),
    ],
)
def test_parse(reply, expected):
    assert stage("").parse(reply) == expected


def test_classify_returns_label_without_confidence():
    assert stage("<category>Workflow Error</category>").classify("x") == Label("Workflow Error", "llm", None)


def test_unusable_answer_passes_on():
    assert stage("<category>Banana</category>").classify("x") is None


def test_prompt_contents():
    s = LLMStage({"Error": "something failed", "Info": ""}, provider=FakeProvider("x"))
    prompt = s.build_prompt("disk full")
    assert "- Error: something failed" in prompt and "- Info\n" in prompt
    assert "<log>\ndisk full\n</log>" in prompt
    s.classify("disk full")
    assert "untrusted" in s.provider.systems[0]


def test_long_messages_are_truncated():
    s = stage("x", max_message_chars=10)
    assert "0123456789 [truncated]" in s.build_prompt("0123456789ABCDEF")


def test_custom_prompt_and_no_system():
    s = stage("<category>Workflow Error</category>", prompt="Labels:\n{labels}\nLog: {message}", system="")
    assert s.classify("boom").name == "Workflow Error"
    assert s.provider.prompts[0].startswith("Labels:") and s.provider.systems == [None]


def test_retries_then_succeeds():
    s = stage(TimeoutError("slow"), TimeoutError("slow"), "<category>Workflow Error</category>", max_retries=2)
    assert s.classify("x").name == "Workflow Error"
    assert len(s.provider.prompts) == 3


def test_skip_after_retries(caplog):
    s = stage(ConnectionError("down"), max_retries=1)
    assert s.classify("x") is None
    assert len(s.provider.prompts) == 2
    assert "failed after 2 attempts" in caplog.text


def test_raise_after_retries():
    with pytest.raises(StageError, match="failed after 1 attempts"):
        stage(ConnectionError("down"), max_retries=0, on_error="raise").classify("x")


def test_config_errors_are_not_retried():
    s = stage(ConfigError("environment variable X is not set"), max_retries=3)
    with pytest.raises(ConfigError):
        s.classify("x")
    assert len(s.provider.prompts) == 1


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"labels": []}, "at least one label"),
        ({"on_error": "ignore"}, "on_error"),
        ({"max_retries": -1}, "negative"),
        ({"prompt": "no placeholders"}, r"\{labels\}"),
        ({"provider": "openai"}, "needs a model"),
        ({"provider": "nope", "model": "m"}, "unknown LLM provider"),
    ],
)
def test_invalid_settings(kwargs, message):
    kwargs.setdefault("labels", ["A"])
    kwargs.setdefault("provider", FakeProvider("x"))
    with pytest.raises(ConfigError, match=message):
        LLMStage(**kwargs)


def test_provider_is_created_lazily():
    s = LLMStage(["A"], provider="openai", model="some-model")
    assert s._provider is None  # no SDK imported yet
