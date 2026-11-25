from datetime import datetime, timezone
from uuid import uuid4

from raf_adk.assemble import assemble
from raf_adk.limits import RECENT_MESSAGES, TOOL_RESULT_PROMPT_CHARS
from raf_adk.types import Event, EventKind, RecallHit, Role


def _event(kind: EventKind, payload: dict) -> Event:
    return Event(
        id=uuid4(),
        session_id=uuid4(),
        kind=kind,
        payload=payload,
        created_at=datetime.now(timezone.utc),
    )


def test_assemble_orders_instructions_recall_then_messages():
    events = [
        _event(EventKind.user_message, {"content": "hello"}),
        _event(EventKind.tool_call, {"id": "c1", "name": "calculate", "arguments": {}}),
        _event(EventKind.run_stopped, {"reason": "completed", "text": "old"}),
    ]
    recalled = [
        RecallHit(source="memory", id=uuid4(), text="likes tea", kind="preference", score=1)
    ]
    assembly = assemble("Be brief.", recalled, events)
    assert assembly.messages[0].role is Role.system
    assert assembly.messages[0].content == "Be brief."
    assert assembly.messages[1].role is Role.system
    assert "likes tea" in (assembly.messages[1].content or "")
    assert assembly.messages[2].role is Role.user
    assert assembly.messages[2].content == "hello"
    assert len(assembly.messages) == 3
    assert assembly.included_event_ids == [str(events[0].id)]
    assert assembly.memory_ids == [str(recalled[0].id)]


def test_assemble_caps_recent_messages_and_truncates_tool_text():
    events = [
        _event(EventKind.user_message, {"content": f"m{index}"})
        for index in range(RECENT_MESSAGES + 5)
    ]
    long_text = "x" * (TOOL_RESULT_PROMPT_CHARS + 500)
    tool_event = _event(
        EventKind.tool_result,
        {"tool_call_id": "c1", "name": "read_note", "content": long_text, "is_error": False},
    )
    events.append(tool_event)
    assembly = assemble("instructions", [], events)
    assert assembly.omitted_event_ids[0] == str(events[0].id)
    assert len(assembly.included_event_ids) == RECENT_MESSAGES
    assert assembly.included_event_ids[-1] == str(tool_event.id)
    tool_message = assembly.messages[-1]
    assert tool_message.content is not None
    assert len(tool_message.content) < len(long_text)
    assert f"event_id={tool_event.id}" in tool_message.content
    assert tool_event.payload["content"] == long_text
