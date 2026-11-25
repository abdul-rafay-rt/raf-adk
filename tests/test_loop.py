import asyncio
from uuid import uuid4

import pytest

from raf_adk.builtin_tools import CALCULATOR_TOOLS, DESK_TOOLS
from raf_adk.errors import ModelParseError, ModelServerError
from raf_adk.loop import Agent
from raf_adk.tools import Tool, ToolArgs
from raf_adk.types import ModelResponse, Role, ToolCall
from tests.fakes import ScriptedModel


def _agent(model: ScriptedModel, tools=None, **kwargs) -> Agent:
    return Agent(
        name="test",
        instructions="Do the task.",
        tools=CALCULATOR_TOOLS if tools is None else tools,
        model=model,
        memory=None,
        **kwargs,
    )


def _call(name: str, arguments: dict, call_id: str = "c1") -> ModelResponse:
    return ModelResponse(
        content=None,
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
    )


@pytest.mark.asyncio
async def test_run_finishes_when_the_model_stops_calling_tools():
    model = ScriptedModel([ModelResponse(content="hello", prompt_tokens=2, completion_tokens=1)])
    result = await _agent(model).run("hi")
    assert result.stop_reason == "completed"
    assert result.text == "hello"
    assert [span.name for span in result.spans] == ["recall", "assemble", "model", "stop"]
    assert result.spans[2].prompt_tokens == 2
    assert result.spans[-1].payload["reason"] == "completed"


@pytest.mark.asyncio
async def test_run_executes_more_than_one_tool_before_the_answer():
    model = ScriptedModel(
        [
            ModelResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="a", name="calculate", arguments={"expression": "2+3"}),
                    ToolCall(id="b", name="calculate", arguments={"expression": "10-1"}),
                ],
            ),
            ModelResponse(content="5 and 9"),
        ]
    )
    result = await _agent(model).run("two sums")
    assert result.stop_reason == "completed"
    assert result.text == "5 and 9"
    tool_spans = [span for span in result.spans if span.name == "tool"]
    assert [span.payload["tool"] for span in tool_spans] == ["calculate", "calculate"]
    assert all(span.error is None for span in tool_spans)
    tool_messages = [message for message in model.calls[1][0] if message.role is Role.tool]
    assert [message.content for message in tool_messages] == ["5", "9"]


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_returned_to_the_model():
    model = ScriptedModel(
        [
            _call("calculate", {"expression": "import os"}),
            ModelResponse(content="that was not arithmetic"),
        ]
    )
    result = await _agent(model).run("do a bad sum")
    assert result.stop_reason == "completed"
    assert "not arithmetic" in (model.calls[1][0][-1].content or "")
    tool_span = next(span for span in result.spans if span.name == "tool")
    assert tool_span.error is not None
    assert "not arithmetic" in tool_span.error


@pytest.mark.asyncio
async def test_unknown_tool_does_not_crash():
    model = ScriptedModel(
        [
            _call("missing", {}),
            ModelResponse(content="I don't have that tool."),
        ]
    )
    result = await _agent(model).run("use a missing tool")
    assert result.text == "I don't have that tool."
    assert "unknown tool" in (model.calls[1][0][-1].content or "")


@pytest.mark.asyncio
async def test_tool_error_limit_stops_the_run():
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(id="a", name="missing", arguments={}),
                    ToolCall(id="b", name="calculate", arguments={"expression": "1+1"}),
                ]
            ),
            ModelResponse(content="should not be called"),
        ]
    )
    result = await _agent(model, max_tool_errors=1).run("fail")
    assert result.stop_reason == "tool_error_limit"
    assert result.text.startswith("Stopped:")
    assert len(model.calls) == 1
    tool_spans = [span for span in result.spans if span.name == "tool"]
    assert tool_spans[0].error is not None
    assert "not executed" in (tool_spans[1].error or "")


@pytest.mark.asyncio
async def test_max_turns_stops_the_run():
    model = ScriptedModel(
        [
            _call("calculate", {"expression": "1+1"}, "a"),
            _call("calculate", {"expression": "2+2"}, "b"),
            ModelResponse(content="unused"),
        ]
    )
    result = await _agent(model, max_turns=2).run("keep going")
    assert result.stop_reason == "max_turns"
    assert len(model.calls) == 2
    assert result.spans[-1].payload["reason"] == "max_turns"


@pytest.mark.asyncio
async def test_model_failures_are_recorded():
    parse_model = ScriptedModel([ModelParseError("no choices")])
    parse_result = await _agent(parse_model).run("hi")
    assert parse_result.stop_reason == "parse_error"
    assert "could not be parsed" in parse_result.text

    server_model = ScriptedModel([ModelServerError("down")])
    server_result = await _agent(server_model).run("hi")
    assert server_result.stop_reason == "model_error"
    assert server_result.spans[-2].error == "down"


@pytest.mark.asyncio
async def test_tool_timeout_is_a_tool_error():
    class SlowArgs(ToolArgs):
        pass

    async def slow(ctx, args):
        del ctx, args
        await asyncio.sleep(1)
        return "late"

    tool = Tool(name="slow", description="slow", args_model=SlowArgs, fn=slow, timeout=0.01)
    model = ScriptedModel([_call("slow", {}), ModelResponse(content="it timed out")])
    result = await _agent(model, tools=[tool]).run("wait")
    assert result.stop_reason == "completed"
    assert "timed out" in (model.calls[1][0][-1].content or "")


@pytest.mark.asyncio
async def test_ephemeral_session_continues_without_a_database():
    session_id = uuid4()
    first = ScriptedModel([ModelResponse(content="one")])
    agent = _agent(first)
    await agent.run("first turn", session_id=session_id)
    second = ScriptedModel([ModelResponse(content="two")])
    agent.model = second
    result = await agent.run("second turn", session_id=session_id)
    assert result.text == "two"
    contents = [message.content for message in second.calls[0][0]]
    assert "first turn" in contents
    assert "one" in contents


@pytest.mark.asyncio
async def test_note_tool_without_memory_returns_an_error_result():
    model = ScriptedModel(
        [
            _call("read_note", {"title": "plan"}),
            ModelResponse(content="Memory is off, so I could not read it."),
        ]
    )
    result = await _agent(model, tools=DESK_TOOLS).run("read the plan")
    assert result.stop_reason == "completed"
    assert "Postgres memory is not enabled" in (model.calls[1][0][-1].content or "")
