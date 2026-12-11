import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from logcascade import ConfigError, MissingDependencyError, StageError
from logcascade.providers import (
    AnthropicProvider,
    GroqProvider,
    OllamaProvider,
    OpenAIProvider,
    create_provider,
)


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


class FakeChatClient:
    """Mimics the OpenAI/Groq client shape and records its arguments."""

    instances = []

    def __init__(self, **kwargs):
        self.init = kwargs
        self.calls = []
        self.chat = ns(completions=ns(create=self._create))
        FakeChatClient.instances.append(self)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return ns(choices=[ns(message=ns(content="<category>A</category>"))])


@pytest.fixture
def fake_sdks(monkeypatch):
    FakeChatClient.instances.clear()
    monkeypatch.setitem(sys.modules, "openai", ns(OpenAI=FakeChatClient))
    monkeypatch.setitem(sys.modules, "groq", ns(Groq=FakeChatClient))

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.init, self.calls = kwargs, []
            self.messages = ns(create=self._create)
            FakeChatClient.instances.append(self)

        def _create(self, **kwargs):
            self.calls.append(kwargs)
            return ns(content=[ns(type="thinking", thinking="hmm"), ns(type="text", text="<category>B</category>")])

    monkeypatch.setitem(sys.modules, "anthropic", ns(Anthropic=FakeAnthropic))
    return FakeChatClient.instances


@pytest.mark.parametrize("cls", [OpenAIProvider, GroqProvider])
def test_chat_providers(cls, fake_sdks):
    provider = cls(model="m", temperature=0, timeout=5)
    assert provider.complete("hi", system="sys") == "<category>A</category>"
    client = fake_sdks[0]
    assert client.init["max_retries"] == 0 and client.init["timeout"] == 5
    assert client.calls[0] == {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        "temperature": 0,
    }
    provider.complete("again")
    assert len(fake_sdks) == 1  # client is reused


def test_unset_options_are_not_sent(fake_sdks):
    OpenAIProvider(model="m").complete("hi")
    assert set(fake_sdks[0].calls[0]) == {"model", "messages"}


def test_anthropic_provider(fake_sdks):
    provider = AnthropicProvider(model="claude", temperature=0.2)
    assert provider.complete("hi", system="sys") == "<category>B</category>"
    call = fake_sdks[0].calls[0]
    assert call["max_tokens"] == 1024 and call["system"] == "sys" and call["temperature"] == 0.2
    assert call["messages"] == [{"role": "user", "content": "hi"}]


def test_api_key_env(fake_sdks, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret")
    OpenAIProvider(model="m", api_key_env="MY_KEY").complete("hi")
    assert fake_sdks[0].init["api_key"] == "secret"
    monkeypatch.delenv("MY_KEY")
    with pytest.raises(ConfigError, match="MY_KEY is not set"):
        OpenAIProvider(model="m", api_key_env="MY_KEY").complete("hi")


def test_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)  # makes `import openai` fail
    with pytest.raises(MissingDependencyError, match=r"logcascade\[openai\]"):
        OpenAIProvider(model="m").complete("hi")


def test_create_provider():
    assert isinstance(create_provider("ollama", model="llama3.2"), OllamaProvider)
    with pytest.raises(ConfigError, match="unknown LLM provider"):
        create_provider("nope", model="m")
    with pytest.raises(ConfigError, match="needs a model"):
        create_provider("openai", model="")


class _OllamaHandler(BaseHTTPRequestHandler):
    requests = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _OllamaHandler.requests.append((self.path, body))
        self.send_response(self.status)
        self.end_headers()
        reply = {"message": {"content": "<category>A</category>"}} if self.status == 200 else {"error": "bad"}
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama_server():
    _OllamaHandler.requests.clear()
    _OllamaHandler.status = 200
    server = HTTPServer(("127.0.0.1", 0), _OllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{server.server_port}"
    server.shutdown()


def test_ollama_provider(ollama_server, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", ollama_server)  # no scheme, like Ollama's own setting
    provider = OllamaProvider(model="llama3.2", temperature=0, max_tokens=50)
    assert provider.complete("hi", system="sys") == "<category>A</category>"
    path, body = _OllamaHandler.requests[0]
    assert path == "/api/chat"
    assert body == {
        "model": "llama3.2",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 50},
    }


def test_ollama_http_error(ollama_server):
    _OllamaHandler.status = 404
    with pytest.raises(StageError, match="HTTP 404"):
        OllamaProvider(model="x", base_url=f"http://{ollama_server}").complete("hi")


def test_ollama_unreachable():
    with pytest.raises(StageError, match="could not reach Ollama"):
        OllamaProvider(model="x", base_url="http://127.0.0.1:9", timeout=2).complete("hi")
