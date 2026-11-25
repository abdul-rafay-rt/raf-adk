"""A model stand-in that returns scripted responses."""

from raf_adk.types import Message, ModelResponse


class ScriptedModel:
    def __init__(self, responses: list[ModelResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[Message], list[dict] | None]] = []

    async def complete(self, messages: list[Message], tools: list[dict] | None = None) -> ModelResponse:
        self.calls.append((messages, tools))
        if not self._responses:
            raise AssertionError("scripted model has no response left")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self) -> None:
        return None
