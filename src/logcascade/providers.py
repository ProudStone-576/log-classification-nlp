"""LLM providers used by :class:`~logcascade.stages.LLMStage`.

Every provider turns a prompt into a reply string. SDKs are imported only when
a provider is first used, so installing logcascade does not pull in any of
them; install the extra for the one you use (``logcascade[openai]``, ...).
Ollama needs no extra package: it is called over its local HTTP API.

To use a provider that is not built in, subclass :class:`LLMProvider` and pass
an instance to ``LLMStage(provider=...)``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type

from .errors import ConfigError, MissingDependencyError, StageError


class LLMProvider(ABC):
    """Sends one prompt to a language model and returns its reply."""

    @abstractmethod
    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        """Return the model's reply to ``prompt``."""


class _ConfiguredProvider(LLMProvider):
    """Shared settings for the built-in providers."""

    #: Default environment variable that holds the API key, if any.
    default_key_env: Optional[str] = None

    def __init__(
        self,
        model: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 60.0,
        api_key_env: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        if not model:
            raise ConfigError(f"{type(self).__name__} needs a model name")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.base_url = base_url
        self._client: Any = None

    def _api_key(self) -> Optional[str]:
        """The key from ``api_key_env``, or ``None`` to let the SDK find it."""
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"environment variable {self.api_key_env} is not set")
        return key

    @staticmethod
    def _messages(prompt: str, system: Optional[str]) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        return messages

    def _options(self) -> Dict[str, Any]:
        options: Dict[str, Any] = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.max_tokens is not None:
            options["max_tokens"] = self.max_tokens
        return options

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


class OpenAIProvider(_ConfiguredProvider):
    """OpenAI, or any OpenAI-compatible API via ``base_url`` (vLLM, LM Studio, ...)."""

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        if self._client is None:
            try:
                import openai
            except ImportError:
                raise MissingDependencyError("openai", "openai") from None
            self._client = openai.OpenAI(
                api_key=self._api_key(),
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # LLMStage retries itself
            )
        response = self._client.chat.completions.create(
            model=self.model, messages=self._messages(prompt, system), **self._options()
        )
        return response.choices[0].message.content or ""


class GroqProvider(_ConfiguredProvider):
    """Groq's hosted models."""

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        if self._client is None:
            try:
                import groq
            except ImportError:
                raise MissingDependencyError("groq", "groq") from None
            self._client = groq.Groq(
                api_key=self._api_key(), base_url=self.base_url, timeout=self.timeout, max_retries=0
            )
        response = self._client.chat.completions.create(
            model=self.model, messages=self._messages(prompt, system), **self._options()
        )
        return response.choices[0].message.content or ""


class AnthropicProvider(_ConfiguredProvider):
    """Anthropic's Claude models."""

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise MissingDependencyError("anthropic", "anthropic") from None
            self._client = anthropic.Anthropic(
                api_key=self._api_key(), base_url=self.base_url, timeout=self.timeout, max_retries=0
            )
        options = self._options()
        options.setdefault("max_tokens", 1024)  # required by the Messages API
        if system:
            options["system"] = system
        response = self._client.messages.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], **options
        )
        return "".join(
            getattr(block, "text", "") for block in response.content if getattr(block, "type", None) == "text"
        )


class OllamaProvider(_ConfiguredProvider):
    """A model served locally by Ollama. Logs never leave the machine.

    The server address comes from ``base_url``, else the ``OLLAMA_HOST``
    environment variable, else ``http://localhost:11434``.
    """

    def _endpoint(self) -> str:
        host = self.base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if "://" not in host:
            host = "http://" + host
        return host.rstrip("/") + "/api/chat"

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "stream": False,
        }
        options = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.max_tokens is not None:
            options["num_predict"] = self.max_tokens
        if options:
            body["options"] = options
        headers = {"Content-Type": "application/json"}
        key = self._api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self._endpoint(), data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise StageError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise StageError(
                f"could not reach Ollama at {self._endpoint()} ({exc.reason}). Is `ollama serve` running?"
            ) from exc
        try:
            return payload["message"]["content"]
        except (KeyError, TypeError):
            raise StageError(f"unexpected reply from Ollama: {str(payload)[:300]}") from None


PROVIDERS: Dict[str, Type[_ConfiguredProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "groq": GroqProvider,
    "ollama": OllamaProvider,
}


def create_provider(name: str, **options: Any) -> LLMProvider:
    """Create a built-in provider by name (``openai``, ``anthropic``, ``groq``, ``ollama``)."""
    try:
        cls = PROVIDERS[name]
    except KeyError:
        raise ConfigError(f"unknown LLM provider {name!r}; use one of {', '.join(sorted(PROVIDERS))}") from None
    return cls(**options)
