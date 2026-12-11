"""Exceptions raised by logcascade."""


class LogCascadeError(Exception):
    """Base class for every error raised by logcascade."""


class ConfigError(LogCascadeError, ValueError):
    """The configuration is invalid. The message names the offending key."""


class StageError(LogCascadeError, RuntimeError):
    """A stage failed while classifying, e.g. an LLM call kept failing."""


class MissingDependencyError(LogCascadeError, ImportError):
    """An optional dependency needed by a stage or provider is not installed."""

    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"'{package}' is required for this feature. Install it with: pip install 'logcascade[{extra}]'"
        )
        self.package = package
        self.extra = extra
