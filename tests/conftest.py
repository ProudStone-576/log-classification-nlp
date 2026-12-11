from __future__ import annotations

from typing import List, Optional

import pytest

from logcascade import LLMProvider


class FakeProvider(LLMProvider):
    """Returns canned replies and records every prompt it was sent."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.prompts: List[str] = []
        self.systems: List[Optional[str]] = []

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return str(reply)


class FakeEncoder:
    """Embeds text as [count of 'error', count of 'login'] and counts calls."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[t.lower().count("error"), t.lower().count("login")] for t in texts]


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()
