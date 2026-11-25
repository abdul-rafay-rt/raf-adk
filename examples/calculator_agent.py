"""Calculator agent. Same loop as the desk agent, with no memory."""

import asyncio
import uuid

from raf_adk.builtin_tools import CALCULATOR_INSTRUCTIONS, CALCULATOR_TOOLS
from raf_adk.errors import ConfigError
from raf_adk.loop import Agent
from raf_adk.model import Model
from raf_adk.trace import format_spans


async def main() -> None:
    try:
        model = Model.from_env()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    agent = Agent(
        name="calculator",
        instructions=CALCULATOR_INSTRUCTIONS,
        tools=CALCULATOR_TOOLS,
        model=model,
        memory=None,
    )
    session_id = uuid.uuid4()
    print("calculator agent. Nothing is written to Postgres. /quit to exit.")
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
            print(f"calc> {result.text}")
            print(format_spans(result.spans, run_id=result.run_id))
            print()
    finally:
        await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
