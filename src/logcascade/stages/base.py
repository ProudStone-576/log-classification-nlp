"""The interface every stage implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from ..result import Label


class Stage(ABC):
    """One step of the cascade.

    A stage either returns a :class:`~logcascade.Label` for a message or
    ``None`` to pass the message on to the next stage. Subclass it to add your
    own stage, then pass an instance to :class:`~logcascade.LogClassifier`.

    ``name`` is set by the classifier from the key the stage is registered
    under, and is what :attr:`Label.stage` reports.
    """

    name: str = ""

    @abstractmethod
    def classify(self, message: str) -> Optional[Label]:
        """Label one message, or return ``None`` to pass it on."""

    def classify_batch(self, messages: Sequence[str]) -> List[Optional[Label]]:
        """Label many messages at once.

        The default calls :meth:`classify` once per message. Stages that can
        work faster in bulk (such as embedding models) override this.
        """
        return [self.classify(message) for message in messages]

    def _label(self, name: str, confidence: Optional[float] = None) -> Label:
        return Label(name=name, stage=self.name or type(self).__name__, confidence=confidence)
