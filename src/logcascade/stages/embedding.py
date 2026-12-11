"""Stage 2: sentence embeddings + a small trained classifier. Fast and cheap."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from ..errors import ConfigError, MissingDependencyError
from ..result import Label
from .base import Stage

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingStage(Stage):
    """Turns each message into a vector and lets a trained classifier label it.

    Args:
        classifier: A fitted scikit-learn style classifier (anything with
            ``predict_proba`` and ``classes_``), or the path to one saved with
            ``joblib.dump``. Only load model files you trust: joblib files can
            run code when loaded.
        model: The sentence-transformers model used to embed messages. Ignored
            when ``encoder`` is given.
        threshold: Minimum probability for the top category. Below it the
            message is passed on to the next stage.
        encoder: Optional object with an ``encode(list_of_str)`` method that
            returns a 2-D array. Use it to plug in another embedding library or
            share one already-loaded model between stages.
        device: Device for sentence-transformers, e.g. ``"cpu"`` or ``"cuda"``.

    Both models are loaded on first use, not when the stage is created.
    """

    def __init__(
        self,
        classifier: Union[str, Path, Any],
        model: str = DEFAULT_EMBEDDING_MODEL,
        threshold: float = 0.5,
        encoder: Any = None,
        device: Optional[str] = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError(f"threshold must be between 0 and 1, got {threshold}")
        self.model = model
        self.threshold = threshold
        self.device = device
        self._classifier_source = classifier
        self._classifier: Any = None if isinstance(classifier, (str, Path)) else classifier
        self._encoder = encoder
        self._lock = threading.Lock()

    # -- lazy loading -----------------------------------------------------

    @property
    def classifier(self) -> Any:
        if self._classifier is None:
            with self._lock:
                if self._classifier is None:
                    self._classifier = _load_classifier(Path(self._classifier_source))
        return self._classifier

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            with self._lock:
                if self._encoder is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError:
                        raise MissingDependencyError("sentence-transformers", "embedding") from None
                    self._encoder = SentenceTransformer(self.model, device=self.device)
        return self._encoder

    # -- classification ---------------------------------------------------

    def classify(self, message: str) -> Optional[Label]:
        return self.classify_batch([message])[0]

    def classify_batch(self, messages: Sequence[str]) -> List[Optional[Label]]:
        if not messages:
            return []
        vectors = self.encoder.encode(list(messages))
        probabilities = self.classifier.predict_proba(vectors)
        classes = list(self.classifier.classes_)
        labels: List[Optional[Label]] = []
        for row in probabilities:
            best = max(range(len(row)), key=lambda i: row[i])
            confidence = float(row[best])
            if confidence < self.threshold:
                labels.append(None)
            else:
                labels.append(self._label(str(classes[best]), round(confidence, 4)))
        return labels

    def __repr__(self) -> str:
        return f"EmbeddingStage(model={self.model!r}, threshold={self.threshold})"


def _load_classifier(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError(f"classifier file not found: {path}")
    try:
        import joblib
    except ImportError:
        raise MissingDependencyError("joblib", "embedding") from None
    classifier = joblib.load(path)
    if not hasattr(classifier, "predict_proba") or not hasattr(classifier, "classes_"):
        raise ConfigError(f"{path} does not hold a fitted classifier with predict_proba() and classes_")
    return classifier
