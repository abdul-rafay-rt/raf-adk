import os
from uuid import UUID, uuid4

import pytest

from raf_adk.builtin_tools import CALCULATOR_TOOLS, DESK_TOOLS
from raf_adk.errors import ConfigError, ModelError
from raf_adk.loop import Agent
from raf_adk.memory.postgres import PostgresMemory
from raf_adk.tools import Tool, ToolArgs
from raf_adk.types import EventKind, ModelResponse, ToolCall
from tests.fakes import ScriptedModel


def _agent_name() -> str:
    return f"agent-{uuid4().hex[:10]}"


def _agent(memory, model, name: str, tools=None, **kwargs) -> Agent:
    return Agent(
        name=name,
        instructions="Use the tools.",
        tools=DESK_TOOLS if tools is None else tools,
        model=model,
        memory=memory,
        **kwargs,
    )


class _BoomArgs(ToolArgs):
    pass


@pytest.mark.asyncio
async def test_events_survive_a_new_connection(memory: PostgresMemory):
    name = _agent_name()
    session_id = uuid4()
    model = ScriptedModel([ModelResponse(content="stored")])
    await _agent(memory, model, name).run("hello from the first process", session_id=session_id)

    again = PostgresMemory(os.environ["DATABASE_URL"])
    await again.setup()
    try:
        events = await again.load_events(session_id)
    finally:
        await again.close()
    assert [event.kind for event in events] == [
        EventKind.user_message,
        EventKind.assistant_message,
        EventKind.run_stopped,
    ]
    assert events[0].payload["content"] == "hello from the first process"
    assert events[1].payload["content"] == "stored"


@pytest.mark.asyncio
async def test_same_session_continues_after_a_new_agent(memory: PostgresMemory):
    name = _agent_name()
    session_id = uuid4()
    first = ScriptedModel([ModelResponse(content="remembered the greeting")])
    await _agent(memory, first, name).run("my favorite tea is oolong", session_id=session_id)
    second = ScriptedModel([ModelResponse(content="still here")])
    result = await _agent(memory, second, name).run("what did I just say?", session_id=session_id)
    assert result.stop_reason == "completed"
    contents = [message.content for message in second.calls[0][0]]
    assert "my favorite tea is oolong" in contents
    assert "remembered the greeting" in contents


@pytest.mark.asyncio
async def test_remember_recall_and_supersede(memory: PostgresMemory):
    name = _agent_name()
    user_id = f"user-{uuid4().hex[:8]}"
    session_id = uuid4()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="remember",
                        arguments={"text": "likes oolong tea", "kind": "preference"},
                    )
                ]
            ),
            ModelResponse(content="Stored."),
        ]
    )
    result = await _agent(memory, model, name).run("remember my tea", session_id=session_id, user_id=user_id)
    assert result.stop_reason == "completed"
    hits = await memory.recall(name, user_id, "oolong tea")
    assert [hit.text for hit in hits.hits] == ["likes oolong tea"]
    events = await memory.load_events(session_id)
    tool_result = next(event for event in events if event.kind is EventKind.tool_result)
    memory_id = UUID(tool_result.payload["content"].split()[-1])
    async with memory._pool.acquire() as conn:
        source = await conn.fetchval(
            "SELECT source_event_id FROM raf_adk.memories WHERE id = $1",
            memory_id,
        )
    assert source == tool_result.id

    await memory.remember(
        agent_name=name,
        user_id=user_id,
        kind="preference",
        text="likes black tea",
        source_event_id=None,
        supersedes=memory_id,
    )
    replaced = await memory.recall(name, user_id, "tea")
    assert [hit.text for hit in replaced.hits] == ["likes black tea"]
    assert memory_id not in [hit.id for hit in replaced.hits]
    with pytest.raises(ValueError):
        await memory.remember(
            agent_name=name,
            user_id=user_id,
            kind="preference",
            text="likes green tea",
            source_event_id=None,
            supersedes=memory_id,
        )


@pytest.mark.asyncio
async def test_documents_are_scoped_to_the_agent_and_searchable(memory: PostgresMemory):
    name = _agent_name()
    other = _agent_name()
    session_id = uuid4()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="w",
                        name="write_note",
                        arguments={"title": "plan", "body": "ship the agent kit"},
                    ),
                    ToolCall(id="r", name="read_note", arguments={"title": "plan"}),
                ]
            ),
            ModelResponse(content="The plan says to ship the agent kit."),
        ]
    )
    result = await _agent(memory, model, name).run("summarize the plan", session_id=session_id)
    assert result.text.startswith("The plan")
    tool_names = [span.payload["tool"] for span in result.spans if span.name == "tool"]
    assert tool_names == ["write_note", "read_note"]
    document = await memory.read_document(name, "plan")
    assert document is not None
    assert document.body == "ship the agent kit"
    assert await memory.read_document(other, "plan") is None
    found = await memory.recall(name, "local", "agent kit")
    assert any(hit.source == "document" and hit.title == "plan" for hit in found.hits)
    missed = await memory.recall(other, "local", "agent kit")
    assert missed.hits == []

    again = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[ToolCall(id="u", name="write_note", arguments={"title": "plan", "body": "revised"})]
            ),
            ModelResponse(content="updated"),
        ]
    )
    await _agent(memory, again, name).run("revise the plan", session_id=session_id)
    revised = await memory.read_document(name, "plan")
    assert revised is not None
    assert revised.body == "revised"
    assert revised.id == document.id


@pytest.mark.asyncio
async def test_missing_note_is_a_recorded_tool_error(memory: PostgresMemory):
    name = _agent_name()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[ToolCall(id="r", name="read_note", arguments={"title": "missing"})]
            ),
            ModelResponse(content="There is no note called missing."),
        ]
    )
    result = await _agent(memory, model, name).run("read the missing note")
    assert result.stop_reason == "completed"
    assert result.text == "There is no note called missing."
    tool_span = next(span for span in result.spans if span.name == "tool")
    assert tool_span.error is not None
    assert "note not found" in tool_span.error
    stored = await memory.spans_for_run(result.run_id)
    assert [span.name for span in stored] == [span.name for span in result.spans]
    assert stored[-1].payload["reason"] == "completed"


@pytest.mark.asyncio
async def test_failed_tool_rolls_back_its_writes(memory: PostgresMemory):
    name = _agent_name()
    user_id = f"user-{uuid4().hex[:8]}"

    async def boom(ctx, args):
        del args
        await ctx.memory.write_document(ctx.agent_name, "scratch", "should vanish")
        await ctx.memory.remember(
            agent_name=ctx.agent_name,
            user_id=ctx.user_id,
            kind="note",
            text="purple telescope should not stick",
            source_event_id=ctx.source_event_id,
        )
        raise RuntimeError("nope")

    tool = Tool(name="boom", description="fail after writing", args_model=_BoomArgs, fn=boom)
    model = ScriptedModel(
        [
            ModelResponse(tool_calls=[ToolCall(id="b", name="boom", arguments={})]),
            ModelResponse(content="The tool failed."),
        ]
    )
    result = await _agent(memory, model, name, tools=[tool]).run("try it", user_id=user_id)
    assert result.stop_reason == "completed"
    assert await memory.read_document(name, "scratch") is None
    found = await memory.recall(name, user_id, "purple telescope")
    assert found.hits == []
    events = await memory.load_events(result.session_id)
    tool_result = next(event for event in events if event.kind is EventKind.tool_result)
    assert tool_result.payload["is_error"] is True
    assert "nope" in tool_result.payload["content"]


@pytest.mark.asyncio
async def test_lexical_recall_without_an_embedding_model(memory: PostgresMemory):
    name = _agent_name()
    user_id = f"user-{uuid4().hex[:8]}"
    await memory.remember(
        agent_name=name,
        user_id=user_id,
        kind="note",
        text="lantern on the desk",
        source_event_id=None,
    )
    await memory.write_document(name, "inventory", "a brass lantern and a rope")
    memories = await memory.recall(name, user_id, "lantern desk")
    assert any(hit.source == "memory" for hit in memories.hits)
    notes = await memory.recall(name, user_id, "brass rope")
    assert any(hit.source == "document" and hit.title == "inventory" for hit in notes.hits)
    for index in range(10):
        await memory.remember(
            agent_name=name,
            user_id=user_id,
            kind="note",
            text=f"widget serial {index} alpha",
            source_event_id=None,
        )
    limited = await memory.recall(name, user_id, "widget alpha")
    assert len(limited.hits) <= 8


@pytest.mark.asyncio
async def test_semantic_recall_merges_with_lexical(memory: PostgresMemory):
    embedder = _Vectors()
    semantic = PostgresMemory(
        os.environ["DATABASE_URL"],
        embedding_model="fake",
        model=embedder,
    )
    try:
        await semantic.setup()
    except Exception as exc:
        await semantic.close()
        message = str(exc).lower()
        if "vector" in message or "extension" in message:
            pytest.skip(f"pgvector is not available: {exc}")
        raise
    try:
        name = _agent_name()
        user_id = f"user-{uuid4().hex[:8]}"
        await semantic.remember(
            agent_name=name,
            user_id=user_id,
            kind="note",
            text="lantern",
            source_event_id=None,
        )
        await semantic.remember(
            agent_name=name,
            user_id=user_id,
            kind="note",
            text="kettle",
            source_event_id=None,
        )
        found = await semantic.recall(name, user_id, "beacon")
        assert found.error is None
        assert found.hits
        assert found.hits[0].text == "lantern"

        embedder.fail = True
        fallback = await semantic.recall(name, user_id, "lantern")
        assert fallback.error is not None
        assert any(hit.text == "lantern" for hit in fallback.hits)
    finally:
        await semantic.close()


@pytest.mark.asyncio
async def test_session_is_bound_to_one_agent_and_user(memory: PostgresMemory):
    session_id = uuid4()
    await memory.ensure_session(session_id, "desk", "local")
    with pytest.raises(ConfigError):
        await memory.ensure_session(session_id, "calculator", "local")


@pytest.mark.asyncio
async def test_calculator_writes_no_rows(memory: PostgresMemory):
    session_id = uuid4()
    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=[ToolCall(id="c", name="calculate", arguments={"expression": "6*7"})]
            ),
            ModelResponse(content="42"),
        ]
    )
    agent = Agent(
        name="calculator",
        instructions="Calculate.",
        tools=CALCULATOR_TOOLS,
        model=model,
        memory=None,
    )
    result = await agent.run("what is 6*7", session_id=session_id)
    assert result.text == "42"
    assert await memory.get_session(session_id) is None
    assert await memory.spans_for_run(result.run_id) == []
    assert await memory.load_events(session_id) == []


class _Vectors:
    def __init__(self) -> None:
        self.fail = False

    async def embed(self, text: str, *, model: str) -> list[float]:
        del model
        if self.fail:
            raise ModelError("embed down")
        if text == "lantern":
            return [1.0, 0.0]
        if text == "kettle":
            return [0.0, 1.0]
        if text == "beacon":
            return [0.9, 0.1]
        return [0.0, 0.0]
