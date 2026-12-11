"""The cascade: route each log through its stages, cheapest first."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Pattern, Sequence, Union

from .errors import ConfigError
from .result import Label
from .stages.base import Stage

DEFAULT_UNCLASSIFIED = "Unclassified"


@dataclass(frozen=True)
class Route:
    """Sends logs from matching sources through their own pipeline.

    A route matches when the log's source is one of ``sources`` or fully
    matches ``source_pattern``. Routes are checked in order; the first match
    wins, and logs that match none use the classifier's default pipeline.
    """

    pipeline: Sequence[str]
    sources: Sequence[str] = field(default_factory=tuple)
    source_pattern: Optional[Pattern[str]] = None

    def matches(self, source: Optional[str]) -> bool:
        if source is None:
            return False
        if source in self.sources:
            return True
        return bool(self.source_pattern and self.source_pattern.fullmatch(source))


class LogClassifier:
    """Classifies log messages by trying stages in order until one answers.

    Args:
        stages: Stages by name. The name is what :attr:`Label.stage` reports.
        pipeline: Stage names to try, in order, for logs that no route
            matches. Defaults to every stage, in the order given.
        routes: Optional per-source pipelines.
        unclassified_label: The label for logs no stage could classify.

    Example::

        clf = LogClassifier(
            stages={
                "rules": RegexStage([(r"Backup completed", "System Notification")]),
                "llm": LLMStage(["Error", "Security Alert"], provider="ollama", model="llama3.2"),
            },
        )
        clf.classify("Backup completed successfully.")
        # Label(name='System Notification', stage='rules', confidence=1.0)

    Most users build one from a YAML file with :meth:`from_config`.
    """

    def __init__(
        self,
        stages: Mapping[str, Stage],
        pipeline: Optional[Sequence[str]] = None,
        routes: Sequence[Route] = (),
        unclassified_label: str = DEFAULT_UNCLASSIFIED,
    ) -> None:
        if not stages:
            raise ConfigError("a classifier needs at least one stage")
        self.stages: Dict[str, Stage] = dict(stages)
        for name, stage in self.stages.items():
            if not isinstance(stage, Stage):
                raise ConfigError(f"stage {name!r} is not a logcascade Stage")
            stage.name = name
        self.pipeline: List[str] = list(pipeline) if pipeline is not None else list(self.stages)
        self.routes: List[Route] = list(routes)
        self.unclassified_label = unclassified_label
        self._check_pipeline(self.pipeline, "pipeline")
        for index, route in enumerate(self.routes):
            self._check_pipeline(route.pipeline, f"routes[{index}].pipeline")

    def _check_pipeline(self, pipeline: Sequence[str], where: str) -> None:
        if not pipeline:
            raise ConfigError(f"{where} is empty")
        for name in pipeline:
            if name not in self.stages:
                raise ConfigError(f"{where} uses unknown stage {name!r}; defined stages: {', '.join(self.stages)}")

    # -- construction ------------------------------------------------------

    @classmethod
    def from_config(cls, path: Union[str, Path]) -> LogClassifier:
        """Build a classifier from a YAML (or JSON) config file.

        Relative file paths in the config are resolved from the config file's
        folder. Models are not loaded until the first log is classified.
        """
        from .config import load_config

        return load_config(path)

    @classmethod
    def from_dict(cls, config: Mapping[str, Any], base_dir: Union[str, Path, None] = None) -> LogClassifier:
        """Build a classifier from an already-parsed config mapping."""
        from .config import build_classifier

        return build_classifier(config, Path(base_dir) if base_dir else Path.cwd())

    # -- classification ----------------------------------------------------

    def pipeline_for(self, source: Optional[str] = None) -> List[str]:
        """The stage names a log from ``source`` goes through."""
        for route in self.routes:
            if route.matches(source):
                return list(route.pipeline)
        return list(self.pipeline)

    def classify(self, message: str, source: Optional[str] = None) -> Label:
        """Classify one log message.

        Args:
            message: The log text.
            source: Where the log came from (an app or service name). Only
                used to pick a route.
        """
        for name in self.pipeline_for(source):
            label = self.stages[name].classify(message)
            if label is not None:
                return label
        return Label(self.unclassified_label)

    def classify_batch(self, messages: Iterable[str], sources: Optional[Iterable[Optional[str]]] = None) -> List[Label]:
        """Classify many messages; faster than calling :meth:`classify` in a loop.

        Each stage receives all the messages that reach it in one call, so
        embedding stages can encode them in a single batch.
        """
        texts = list(messages)
        origins: List[Optional[str]] = list(sources) if sources is not None else [None] * len(texts)
        if len(origins) != len(texts):
            raise ValueError(f"got {len(texts)} messages but {len(origins)} sources")

        pipelines = [self.pipeline_for(source) for source in origins]
        results: List[Optional[Label]] = [None] * len(texts)
        depth = max((len(p) for p in pipelines), default=0)
        for step in range(depth):
            waiting: Dict[str, List[int]] = defaultdict(list)
            for index, pipeline in enumerate(pipelines):
                if results[index] is None and step < len(pipeline):
                    waiting[pipeline[step]].append(index)
            for name, indexes in waiting.items():
                labels = self.stages[name].classify_batch([texts[i] for i in indexes])
                for index, label in zip(indexes, labels):
                    results[index] = label
        return [label or Label(self.unclassified_label) for label in results]

    def __repr__(self) -> str:
        return f"LogClassifier(stages={list(self.stages)}, pipeline={self.pipeline}, routes={len(self.routes)})"


def compile_route(
    pipeline: Sequence[str],
    sources: Union[str, Sequence[str], None] = None,
    source_pattern: Optional[str] = None,
) -> Route:
    """Build a :class:`Route`, compiling ``source_pattern``."""
    if sources is None and source_pattern is None:
        raise ConfigError("a route needs 'source' or 'source_pattern'")
    if isinstance(sources, str):
        sources = (sources,)
    pattern = None
    if source_pattern is not None:
        try:
            pattern = re.compile(source_pattern)
        except re.error as exc:
            raise ConfigError(f"invalid source_pattern {source_pattern!r}: {exc}") from None
    return Route(pipeline=tuple(pipeline), sources=tuple(sources or ()), source_pattern=pattern)
