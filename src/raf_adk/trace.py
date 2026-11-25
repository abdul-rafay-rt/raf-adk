"""Print a run in the order the loop recorded it."""

import asyncio
import sys
from typing import Any
from uuid import UUID

from raf_adk.types import Span


def format_spans(spans: list[Span], *, run_id: UUID | None = None) -> str:
    lines: list[str] = []
    if run_id is not None:
        lines.append(f"run {run_id}")
    for span in spans:
        lines.append(_format_span(span))
    return "\n".join(lines)


def _format_span(span: Span) -> str:
    if span.name == "recall":
        line = (
            "recall "
            f"memories={_ids(span.payload.get("memory_ids"))} "
            f"documents={_ids(span.payload.get("document_ids"))}"
        )
    elif span.name == "assemble":
        line = (
            "assemble "
            f"included={_ids(span.payload.get("included_event_ids"))} "
            f"omitted={_ids(span.payload.get("omitted_event_ids"))}"
        )
    elif span.name == "model":
        parts = [f"model turn={span.payload.get("turn")}"]
        if span.latency_ms is not None:
            parts.append(f"latency_ms={span.latency_ms}")
        if span.prompt_tokens is not None:
            parts.append(f"prompt_tokens={span.prompt_tokens}")
        if span.completion_tokens is not None:
            parts.append(f"completion_tokens={span.completion_tokens}")
        line = " ".join(parts)
    elif span.name == "tool":
        parts = [f"tool name={span.payload.get("tool")}"]
        if span.latency_ms is not None:
            parts.append(f"latency_ms={span.latency_ms}")
        line = " ".join(parts)
    elif span.name == "stop":
        line = f"stop reason={span.payload.get("reason")}"
    else:
        line = span.name
    if span.error:
        line = f"{line} error={span.error}"
    return line


def _ids(values: Any) -> str:
    if not isinstance(values, list) or not values:
        return "-"
    return ",".join(str(value) for value in values)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m raf_adk.trace RUN_ID")
    try:
        run_id = UUID(sys.argv[1])
    except ValueError:
        raise SystemExit(f"not a run id: {sys.argv[1]}") from None
    asyncio.run(_print(run_id))


async def _print(run_id: UUID) -> None:
    from raf_adk.memory.postgres import PostgresMemory

    memory = PostgresMemory.from_env()
    await memory.setup()
    try:
        spans = await memory.spans_for_run(run_id)
    finally:
        await memory.close()
    if not spans:
        print(f"no spans for {run_id}")
        return
    print(format_spans(spans, run_id=run_id))


if __name__ == "__main__":
    main()
