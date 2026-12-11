"""The result type returned for every classified log."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Label:
    """The label given to one log message.

    Attributes:
        name: The category, e.g. ``"Security Alert"``.
        stage: The name of the stage that produced the label, or ``None`` when
            no stage could classify the message (the label is then the
            classifier's ``unclassified_label``).
        confidence: How sure the stage was, from 0 to 1. Rule matches report
            ``1.0``; LLM stages report ``None`` because language models do
            not give a reliable probability.
    """

    name: str
    stage: Optional[str] = None
    confidence: Optional[float] = None

    @property
    def classified(self) -> bool:
        """``True`` when a stage produced this label."""
        return self.stage is not None

    def __str__(self) -> str:
        return self.name
