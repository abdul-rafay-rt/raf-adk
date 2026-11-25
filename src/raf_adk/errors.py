"""Errors the runtime records or raises.

Tool failures are not these types. A tool that fails becomes a tool result the
model can answer, until the tool-error limit stops the run.
"""


class RafAdkError(Exception):
    """Base error for the kit."""


class ConfigError(RafAdkError):
    """Missing or inconsistent configuration."""


class ModelError(RafAdkError):
    """The model request failed in a way the loop should stop on."""


class ModelParseError(ModelError):
    """The model returned a payload the adapter cannot use."""


class ModelServerError(ModelError):
    """Timeout or HTTP 5xx. The client retries this once."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
