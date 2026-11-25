"""Context assembly. Instructions, then recalled rows, then recent messages."""

from pydantic import BaseModel, Field

from raf_adk.limits import RECALL_TEXT_CHARS, RECENT_MESSAGES, TOOL_RESULT_PROMPT_CHARS
from raf_adk.types import Event, EventKind, Message, RecallHit, Role, ToolCall

PROMPT_KINDS = {
    EventKind.user_message,
    EventKind.assistant_message,
    EventKind.tool_result,
}


class Assembly(BaseModel):
    messages: list[Message]
    included_event_ids: list[str] = Field(default_factory=list)
    omitted_event_ids: list[str] = Field(default_factory=list)
    memory_ids: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)


def assemble(instructions: str, recalled: list[RecallHit], events: list[Event]) -> Assembly:
    """Build the prompt for one model call.

    The order is fixed: instructions, recalled rows, then the most recent
    messages. Older prompt events stay in the log and are reported as omitted.
    Tool-call audit rows are not copied in again, because the assistant message
    already carries those calls.
    """
    prompt_events = [event for event in events if event.kind in PROMPT_KINDS]
    omitted = prompt_events[:-RECENT_MESSAGES] if len(prompt_events) > RECENT_MESSAGES else []
    included = prompt_events[-RECENT_MESSAGES:]

    messages = [Message(role=Role.system, content=instructions)]
    if recalled:
        messages.append(Message(role=Role.system, content=_recall_block(recalled)))
    messages.extend(_message_from_event(event) for event in included)

    return Assembly(
        messages=messages,
        included_event_ids=[str(event.id) for event in included],
        omitted_event_ids=[str(event.id) for event in omitted],
        memory_ids=[str(hit.id) for hit in recalled if hit.source == "memory"],
        document_ids=[str(hit.id) for hit in recalled if hit.source == "document"],
    )


def _message_from_event(event: Event) -> Message:
    if event.kind is EventKind.user_message:
        return Message(role=Role.user, content=str(event.payload.get("content") or ""))
    if event.kind is EventKind.assistant_message:
        calls = [
            ToolCall.model_validate(call) for call in event.payload.get("tool_calls") or []
        ]
        content = event.payload.get("content")
        return Message(
            role=Role.assistant,
            content=content if isinstance(content, str) else None,
            tool_calls=calls,
        )
    content = str(event.payload.get("content") or "")
    if len(content) > TOOL_RESULT_PROMPT_CHARS:
        content = content[:TOOL_RESULT_PROMPT_CHARS] + f"\n[truncated event_id={event.id}]"
    name = event.payload.get("name")
    return Message(
        role=Role.tool,
        content=content,
        tool_call_id=str(event.payload.get("tool_call_id") or ""),
        name=name if isinstance(name, str) else None,
    )


def _recall_block(hits: list[RecallHit]) -> str:
    lines = ["Recalled context:"]
    for hit in hits:
        text = hit.text if len(hit.text) <= RECALL_TEXT_CHARS else hit.text[:RECALL_TEXT_CHARS] + "..."
        if hit.source == "memory":
            lines.append(f"- memory {hit.id} ({hit.kind}): {text}")
        else:
            lines.append(f"- document {hit.id} title={hit.title}: {text}")
    return "\n".join(lines)
