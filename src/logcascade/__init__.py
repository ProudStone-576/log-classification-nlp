"""logcascade: classify log messages cheaply, trying rules, then models, then an LLM.

Quick start::

    from logcascade import LogClassifier

    clf = LogClassifier.from_config("logcascade.yaml")
    label = clf.classify("Backup completed successfully.", source="BillingSystem")
    print(label.name, label.stage, label.confidence)
"""

from .classifier import LogClassifier, Route, compile_route
from .errors import ConfigError, LogCascadeError, MissingDependencyError, StageError
from .providers import LLMProvider
from .result import Label
from .stages import EmbeddingStage, LLMStage, RegexStage, Rule, Stage

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "EmbeddingStage",
    "LLMProvider",
    "LLMStage",
    "Label",
    "LogCascadeError",
    "LogClassifier",
    "MissingDependencyError",
    "RegexStage",
    "Route",
    "Rule",
    "Stage",
    "StageError",
    "__version__",
    "compile_route",
]
