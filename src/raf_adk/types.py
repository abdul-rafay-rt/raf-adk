"""Canonical messages, events, and rows shared by the loop and Postgres."""

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class Role(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


class Message(BaseModel):
    role: Role
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class EventKind(str, Enum):
    user_message = "user_message"
    assistant_message = "assistant_message"
    tool_call = "tool_call"
    tool_result = "tool_result"
    model_error = "model_error"
    run_stopped = "run_stopped"


class Event(BaseModel):
    id: UUID
    session_id: UUID
    kind: EventKind
    payload: dict[str, Any]
    created_at: datetime


class MemoryKind(str, Enum):
    note = "note"
    preference = "preference"


class Document(BaseModel):
    id: UUID
    agent_name: str
    title: str
    body: str
    created_at: datetime
    updated_at: datetime


class RecallHit(BaseModel):
    source: str
    id: UUID
    text: str
    title: str | None = None
    kind: str | None = None
    score: float = 0


class Span(BaseModel):
    id: UUID
    run_id: UUID
    session_id: UUID
    name: str
    payload: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    created_at: datetime | None = None


class ModelResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class RunResult(BaseModel):
    run_id: UUID
    session_id: UUID
    text: str
    stop_reason: str
    spans: list[Span] = Field(default_factory=list)
