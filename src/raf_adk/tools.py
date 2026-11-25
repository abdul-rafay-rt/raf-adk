"""Tool registry. A tool is a pydantic argument model, a description, and a function."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from raf_adk.limits import TOOL_TIMEOUT_SECONDS


class ToolContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: UUID
    agent_name: str
    user_id: str
    memory: Any = None
    run_id: UUID | None = None
    source_event_id: UUID | None = None


class ToolResult(BaseModel):
    content: str
    is_error: bool = False


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


ToolFn = Callable[[ToolContext, BaseModel], Awaitable[str]]


class Tool:
    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[ToolArgs],
        fn: ToolFn,
        timeout: float = TOOL_TIMEOUT_SECONDS,
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.fn = fn
        self.timeout = timeout

    def schema(self) -> dict[str, Any]:
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            parsed = self.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(content=f"invalid arguments: {exc.errors()}", is_error=True)
        try:
            value = await asyncio.wait_for(self.fn(ctx, parsed), self.timeout)
        except TimeoutError:
            return ToolResult(content=f"tool {self.name} timed out", is_error=True)
        except Exception as exc:
            return ToolResult(content=f"{type(exc).__name__}: {exc}", is_error=True)
        return ToolResult(content=str(value), is_error=False)


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate tool name")

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    async def execute(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(content=f"unknown tool: {name}", is_error=True)
        return await tool.execute(arguments, ctx)
