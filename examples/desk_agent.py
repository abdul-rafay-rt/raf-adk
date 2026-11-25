"""Desk agent. Terminal chat with Postgres memory."""

import asyncio
import os
import uuid

from raf_adk.builtin_tools import DESK_INSTRUCTIONS, DESK_TOOLS
from raf_adk.errors import ConfigError
from raf_adk.loop import Agent
from raf_adk.memory.postgres import PostgresMemory
from raf_adk.model import Model
from raf_adk.trace import format_spans


def _session_id() -> uuid.UUID:
    raw = os.environ.get("SESSION_ID")
    if not raw:
        return uuid.uuid4()
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise SystemExit(f"SESSION_ID is not a UUID: {raw}") from None


async def main() -> None:
    try:
        memory = PostgresMemory.from_env()
        model = Model.from_env()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    await memory.setup()
    agent = Agent(
        name="desk",
        instructions=DESK_INSTRUCTIONS,
        tools=DESK_TOOLS,
        model=model,
        memory=memory,
    )
    session_id = _session_id()
    print(f"session {session_id}")
    print("Export SESSION_ID to this value to continue after a restart. /quit to exit.")
    try:
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text in {"/quit", "/exit"}:
                break
            result = await agent.run(text, session_id=session_id)
            print(f"desk> {result.text}")
            print(format_spans(result.spans, run_id=result.run_id))
            print()
    finally:
        await model.aclose()
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main())
