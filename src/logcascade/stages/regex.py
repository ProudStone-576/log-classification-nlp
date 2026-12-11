"""Stage 1: fixed patterns. Free and instant."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Pattern, Sequence, Tuple, Union

from ..errors import ConfigError
from ..result import Label
from .base import Stage

_FLAGS = {
    "IGNORECASE": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "DOTALL": re.DOTALL,
    "VERBOSE": re.VERBOSE,
    "ASCII": re.ASCII,
}


@dataclass(frozen=True)
class Rule:
    """A pattern and the label it gives to the messages it matches."""

    pattern: Pattern[str]
    label: str

    @classmethod
    def compile(cls, pattern: str, label: str, flags: Sequence[str] = ()) -> Rule:
        bits = 0
        for flag in flags:
            try:
                bits |= _FLAGS[flag.upper()]
            except KeyError:
                raise ConfigError(f"unknown regex flag {flag!r}; use one of {', '.join(sorted(_FLAGS))}") from None
        try:
            compiled = re.compile(pattern, bits)
        except re.error as exc:
            raise ConfigError(f"invalid regex {pattern!r}: {exc}") from None
        return cls(pattern=compiled, label=label)


RuleLike = Union[Rule, Tuple[str, str]]


class RegexStage(Stage):
    """Labels a message with the first rule whose pattern is found in it.

    Rules are tried in order and use :func:`re.search`, so a pattern matches
    anywhere in the message unless it is anchored with ``^`` / ``$``.

    Example::

        RegexStage([
            (r"User \\w+ logged (in|out)", "User Action"),
            (r"^Backup completed", "System Notification"),
        ])
    """

    def __init__(self, rules: Iterable[RuleLike]) -> None:
        self.rules: List[Rule] = [rule if isinstance(rule, Rule) else Rule.compile(rule[0], rule[1]) for rule in rules]

    def classify(self, message: str) -> Optional[Label]:
        for rule in self.rules:
            if rule.pattern.search(message):
                return self._label(rule.label, 1.0)
        return None

    def __repr__(self) -> str:
        return f"RegexStage({len(self.rules)} rules)"
