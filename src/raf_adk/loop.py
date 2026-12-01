"""The agent loop.

`Agent.run` loads the session, recalls, asks the model, executes tool calls,
and stops when the model is done or a limit fires. With `memory=None` the same
loop keeps the turn in the process and writes nothing durable.
"""

import time
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from raf_adk.assemble import assemble
from raf_adk.errors import ModelError, ModelParseError
from raf_adk.limits import DEFAULT_USER_ID, MAX_MODEL_TURNS, MAX_TOOL_ERRORS
from raf_adk.memory.postgres import PostgresMemory
from raf_adk.tools import Tool, ToolContext, ToolRegistry, ToolResult
from raf_adk.types import Event, EventKind, ModelResponse, RunResult, Span, ToolCall


class _ToolRollback(Exception):
    def __init__(self, result: ToolResult) -> None:
        super().__init__(result.content)
        self.result = result


class Agent:
    def __init__(
        self,
        *,
        name: str,
        instructions: str,
        tools: list[Tool],
        model: Any,
        memory: PostgresMemory | None = None,
        max_turns: int = MAX_MODEL_TURNS,
        max_tool_errors: int = MAX_TOOL_ERRORS,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if max_tool_errors < 1:
            raise ValueError("max_tool_errors must be at least 1")
        self.name = name
        self.instructions = instructions
        self.model = model
        self.memory = memory
        self.max_turns = max_turns
        self.max_tool_errors = max_tool_errors
        self.registry = ToolRegistry(tools)
        self._ephemeral: dict[UUID, list[Event]] = {}

    async def run(
        self,
        user_text: str,
        *,
        session_id: UUID | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> RunResult:
        """Run one user message until the model stops calling tools or a limit fires."""
        run_id = uuid4()
        spans: list[Span] = []
        session_id, active_user, events = await self._start(session_id, user_id, user_text)
        stop_reason: str | None = None
        final_text = ""
        tool_errors = 0
        turn = 0

        while turn < self.max_turns and stop_reason is None:
            turn += 1
            assembly, recall_error, recall_ms = await self._prepare(
                active_user, user_text, events
            )
            await self._span(
                spans,
                run_id,
                session_id,
                "recall",
                {
                    "query": user_text[:2000],
                    "memory_ids": assembly.memory_ids,
                    "document_ids": assembly.document_ids,
                },
                latency_ms=recall_ms,
                error=recall_error,
            )
            await self._span(
                spans,
                run_id,
                session_id,
                "assemble",
                {
                    "included_event_ids": assembly.included_event_ids,
                    "omitted_event_ids": assembly.omitted_event_ids,
                    "memory_ids": assembly.memory_ids,
                    "document_ids": assembly.document_ids,
                },
            )

            started = time.perf_counter()
            try:
                response = await self.model.complete(
                    assembly.messages,
                    self.registry.schemas() or None,
                )
            except ModelParseError as exc:
                stop_reason = "parse_error"
                final_text = f"Stopped: the model response could not be parsed. {exc}"
                events = await self._fail_model(
                    spans, events, run_id, session_id, turn, assembly, started, stop_reason, exc
                )
                break
            except ModelError as exc:
                stop_reason = "model_error"
                final_text = f"Stopped: the model request failed. {exc}"
                events = await self._fail_model(
                    spans, events, run_id, session_id, turn, assembly, started, stop_reason, exc
                )
                break

            if not isinstance(response, ModelResponse):
                stop_reason = "parse_error"
                final_text = "Stopped: the model response could not be parsed. unexpected response"
                await self._span(
                    spans,
                    run_id,
                    session_id,
                    "model",
                    _model_payload(turn, assembly),
                    latency_ms=_elapsed_ms(started),
                    error=final_text,
                )
                events = await self._append(
                    events,
                    session_id,
                    EventKind.model_error,
                    {"error": final_text, "stop_reason": stop_reason},
                )
                break

            await self._span(
                spans,
                run_id,
                session_id,
                "model",
                _model_payload(turn, assembly),
                latency_ms=_elapsed_ms(started),
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
            )
            events = await self._append(
                events,
                session_id,
                EventKind.assistant_message,
                {
                    "content": response.content,
                    "tool_calls": [call.model_dump(exclude_none=True) for call in response.tool_calls],
                },
            )
            if not response.tool_calls:
                stop_reason = "completed"
                final_text = response.content or ""
                break

            limit_hit = False
            for call in response.tool_calls:
                if limit_hit:
                    result, events = await self._execute_tool(
                        call,
                        events,
                        session_id,
                        active_user,
                        run_id,
                        spans,
                        preset=ToolResult(
                            content="not executed: tool error limit reached",
                            is_error=True,
                        ),
                    )
                    continue
                result, events = await self._execute_tool(
                    call, events, session_id, active_user, run_id, spans
                )
                if result.is_error:
                    tool_errors += 1
                    if tool_errors >= self.max_tool_errors:
                        limit_hit = True
            if limit_hit:
                stop_reason = "tool_error_limit"
                final_text = "Stopped: too many tool errors."

        if stop_reason is None:
            stop_reason = "max_turns"
            final_text = "Stopped: reached the maximum number of model turns."

        events = await self._append(
            events,
            session_id,
            EventKind.run_stopped,
            {"reason": stop_reason, "text": final_text},
        )
        await self._span(spans, run_id, session_id, "stop", {"reason": stop_reason})
        if self.memory is None:
            self._ephemeral[session_id] = list(events)
        return RunResult(
            run_id=run_id,
            session_id=session_id,
            text=final_text,
            stop_reason=stop_reason,
            spans=spans,
        )

    async def _start(
        self,
        session_id: UUID | None,
        user_id: str,
        user_text: str,
    ) -> tuple[UUID, str, list[Event]]:
        if self.memory is None:
            session_id = session_id or uuid4()
            events = list(self._ephemeral.get(session_id, []))
            events = await self._append(
                events, session_id, EventKind.user_message, {"content": user_text}
            )
            return session_id, user_id, events
        async with self.memory.transaction():
            session_id, active_user = await self.memory.ensure_session(
                session_id, self.name, user_id
            )
            await self.memory.append_event(
                session_id, EventKind.user_message, {"content": user_text}
            )
        return session_id, active_user, await self.memory.load_events(session_id)

    async def _prepare(self, user_id: str, user_text: str, events: list[Event]):
        started = time.perf_counter()
        recalled = []
        recall_error = None
        if self.memory is not None:
            outcome = await self.memory.recall(self.name, user_id, user_text)
            recalled = outcome.hits
            recall_error = outcome.error
        assembly = assemble(self.instructions, recalled, events)
        return assembly, recall_error, _elapsed_ms(started)

    async def _fail_model(
        self,
        spans: list[Span],
        events: list[Event],
        run_id: UUID,
        session_id: UUID,
        turn: int,
        assembly: Any,
        started: float,
        stop_reason: str,
        exc: Exception,
    ) -> list[Event]:
        await self._span(
            spans,
            run_id,
            session_id,
            "model",
            _model_payload(turn, assembly),
            latency_ms=_elapsed_ms(started),
            error=str(exc),
        )
        return await self._append(
            events,
            session_id,
            EventKind.model_error,
            {"error": str(exc), "stop_reason": stop_reason},
        )

    async def _execute_tool(
        self,
        call: ToolCall,
        events: list[Event],
        session_id: UUID,
        user_id: str,
        run_id: UUID,
        spans: list[Span],
        *,
        preset: ToolResult | None = None,
    ) -> tuple[ToolResult, list[Event]]:
        result_event_id = uuid4()
        ctx = ToolContext(
            session_id=session_id,
            agent_name=self.name,
            user_id=user_id,
            memory=self.memory,
            run_id=run_id,
            source_event_id=result_event_id,
        )
        started = time.perf_counter()
        if self.memory is None:
            result = preset or await self.registry.execute(call.name, call.arguments, ctx)
            events = await self._append(
                events, session_id, EventKind.tool_call, _call_payload(call)
            )
            events = await self._append(
                events,
                session_id,
                EventKind.tool_result,
                _tool_payload(call, result),
                event_id=result_event_id,
            )
        elif preset is not None:
            async with self.memory.transaction():
                await self.memory.append_event(
                    session_id, EventKind.tool_call, _call_payload(call)
                )
                await self.memory.append_event(
                    session_id,
                    EventKind.tool_result,
                    _tool_payload(call, preset),
                    event_id=result_event_id,
                )
            result = preset
            events = await self.memory.load_events(session_id)
        else:
            try:
                async with self.memory.transaction():
                    await self.memory.append_event(
                        session_id, EventKind.tool_call, _call_payload(call)
                    )
                    await self.memory.append_event(
                        session_id,
                        EventKind.tool_result,
                        _tool_payload(call, ToolResult(content="")),
                        event_id=result_event_id,
                    )
                    result = await self.registry.execute(call.name, call.arguments, ctx)
                    if result.is_error:
                        raise _ToolRollback(result)
                    await self.memory.update_event_payload(
                        result_event_id, _tool_payload(call, result)
                    )
            except _ToolRollback as rolled:
                result = rolled.result
                async with self.memory.transaction():
                    await self.memory.append_event(
                        session_id, EventKind.tool_call, _call_payload(call)
                    )
                    await self.memory.append_event(
                        session_id,
                        EventKind.tool_result,
                        _tool_payload(call, result),
                        event_id=result_event_id,
                    )
            events = await self.memory.load_events(session_id)
        await self._span(
            spans,
            run_id,
            session_id,
            "tool",
            {"tool": call.name, "tool_call_id": call.id, "is_error": result.is_error},
            latency_ms=_elapsed_ms(started),
            error=result.content if result.is_error else None,
        )
        return result, events

    async def _append(
        self,
        events: list[Event],
        session_id: UUID,
        kind: EventKind,
        payload: dict[str, Any],
        *,
        event_id: UUID | None = None,
    ) -> list[Event]:
        event_id = event_id or uuid4()
        if self.memory is None:
            events.append(_event(session_id, kind, payload, event_id))
            return events
        await self.memory.append_event(session_id, kind, payload, event_id=event_id)
        return await self.memory.load_events(session_id)

    async def _span(
        self,
        spans: list[Span],
        run_id: UUID,
        session_id: UUID,
        name: str,
        payload: dict[str, Any],
        *,
        latency_ms: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        error: str | None = None,
    ) -> None:
        span = Span(
            id=uuid4(),
            run_id=run_id,
            session_id=session_id,
            name=name,
            payload=payload,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error=error,
            created_at=datetime.now(timezone.utc),
        )
        spans.append(span)
        if self.memory is not None:
            await self.memory.write_span(span)


def _model_payload(turn: int, assembly: Any) -> dict[str, Any]:
    return {
        "turn": turn,
        "memory_ids": assembly.memory_ids,
        "document_ids": assembly.document_ids,
    }


def _call_payload(call: ToolCall) -> dict[str, Any]:
    return {"id": call.id, "name": call.name, "arguments": call.arguments}


def _tool_payload(call: ToolCall, result: ToolResult) -> dict[str, Any]:
    return {
        "tool_call_id": call.id,
        "name": call.name,
        "content": result.content,
        "is_error": result.is_error,
    }


def _event(session_id: UUID, kind: EventKind, payload: dict[str, Any], event_id: UUID) -> Event:
    return Event(
        id=event_id,
        session_id=session_id,
        kind=kind,
        payload=payload,
        created_at=datetime.now(timezone.utc),
    )


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
