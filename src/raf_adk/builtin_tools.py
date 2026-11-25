"""Tools the reference agents share. Note tools talk only to Postgres."""

import ast
import math
from typing import Any
from uuid import UUID

from pydantic import Field

from raf_adk.tools import Tool, ToolArgs, ToolContext
from raf_adk.types import MemoryKind

_MAX_ABS = 10**12
_MAX_NODES = 40
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_UNARY = (ast.UAdd, ast.USub)


class RememberArgs(ToolArgs):
    text: str = Field(min_length=1, description="Fact or preference to store.")
    kind: MemoryKind = Field(description="preference for a user preference, note for a fact.")
    supersedes: UUID | None = Field(
        default=None,
        description="Id of the memory this one replaces. The older row is kept.",
    )


class RecallArgs(ToolArgs):
    query: str = Field(min_length=1, description="Text to search for in memories and notes.")


class ListNotesArgs(ToolArgs):
    pass


class ReadNoteArgs(ToolArgs):
    title: str = Field(min_length=1, description="Exact note title.")


class WriteNoteArgs(ToolArgs):
    title: str = Field(min_length=1, description="Note title. An existing title is replaced.")
    body: str = Field(description="Full note body.")


class CalculateArgs(ToolArgs):
    expression: str = Field(
        min_length=1,
        description="Arithmetic using numbers, parentheses, and + - * / // % **.",
    )


def _memory(ctx: ToolContext) -> Any:
    if ctx.memory is None:
        raise RuntimeError("Postgres memory is not enabled")
    return ctx.memory


async def _remember(ctx: ToolContext, args: RememberArgs) -> str:
    if ctx.source_event_id is None:
        raise RuntimeError("remember requires a source event")
    memory_id = await _memory(ctx).remember(
        agent_name=ctx.agent_name,
        user_id=ctx.user_id,
        kind=args.kind.value,
        text=args.text,
        source_event_id=ctx.source_event_id,
        supersedes=args.supersedes,
    )
    return f"remembered {memory_id}"


async def _recall(ctx: ToolContext, args: RecallArgs) -> str:
    found = await _memory(ctx).recall(ctx.agent_name, ctx.user_id, args.query)
    lines = []
    if found.error:
        lines.append(f"semantic recall failed: {found.error}")
    if not found.hits and not lines:
        return "no matches"
    for hit in found.hits:
        if hit.source == "memory":
            lines.append(f"memory {hit.id} ({hit.kind}): {hit.text}")
        else:
            lines.append(f"document {hit.id} title={hit.title}: {hit.text}")
    return "\n".join(lines)


async def _list_notes(ctx: ToolContext, args: ListNotesArgs) -> str:
    del args
    documents = await _memory(ctx).list_documents(ctx.agent_name)
    if not documents:
        return "no notes"
    return "\n".join(document.title for document in documents)


async def _read_note(ctx: ToolContext, args: ReadNoteArgs) -> str:
    document = await _memory(ctx).read_document(ctx.agent_name, args.title)
    if document is None:
        raise LookupError(f"note not found: {args.title}")
    return document.body


async def _write_note(ctx: ToolContext, args: WriteNoteArgs) -> str:
    document_id = await _memory(ctx).write_document(ctx.agent_name, args.title, args.body)
    return f"wrote {args.title} ({document_id})"


async def _calculate(ctx: ToolContext, args: CalculateArgs) -> str:
    del ctx
    return evaluate_expression(args.expression)


def evaluate_expression(expression: str) -> str:
    """Evaluate a constrained arithmetic expression. Anything else is an error."""
    expression = expression.strip()
    if not expression:
        raise ValueError("expression is not arithmetic")
    if len(expression) > 200:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression is not arithmetic") from exc
    if len(list(ast.walk(tree))) > _MAX_NODES:
        raise ValueError("expression is too complex")
    try:
        value = _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise ValueError("division by zero") from exc
    return _format_number(value)


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("expression is not arithmetic")
        if abs(node.value) > _MAX_ABS:
            raise ValueError("number is too large")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, _BINOPS):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 8 or abs(left) > 10_000):
            raise ValueError("exponent is too large")
        result = _apply(node.op, left, right)
        if isinstance(result, complex) or isinstance(result, bool):
            raise ValueError("expression is not arithmetic")
        if not isinstance(result, (int, float)) or abs(result) > _MAX_ABS:
            raise ValueError("result is too large")
        return result
    raise ValueError("expression is not arithmetic")


def _apply(op: ast.operator, left: int | float, right: int | float) -> Any:
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.Div):
        return left / right
    if isinstance(op, ast.FloorDiv):
        return left // right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.Pow):
        return left**right
    raise ValueError("expression is not arithmetic")


def _format_number(value: int | float) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("result is not a finite number")
        if value.is_integer():
            return str(int(value))
        return format(value, ".12g")
    return str(value)


DESK_INSTRUCTIONS = """You are the desk agent. Use tools for anything stored or calculated. Do not guess.

- remember stores a preference or a fact. Use kind "preference" when the user states a preference.
- list_notes, read_note, and write_note are the notebook. List and read a note before you summarize it. Titles must match exactly.
- recall searches memories and notes. The runtime also recalls before each model call.
- calculate evaluates arithmetic and nothing else.
- When a tool returns an error, explain the error. Do not invent a note or a memory.
""".strip()

CALCULATOR_INSTRUCTIONS = """You are a calculator. Call the calculate tool for every arithmetic question and answer with its result. If the tool returns an error, explain that error. Do not store anything.
""".strip()

DESK_TOOLS = [
    Tool(
        name="list_notes",
        description="List note titles for this agent.",
        args_model=ListNotesArgs,
        fn=_list_notes,
    ),
    Tool(
        name="read_note",
        description="Read one note body by exact title.",
        args_model=ReadNoteArgs,
        fn=_read_note,
    ),
    Tool(
        name="write_note",
        description="Insert a note or replace the body of an existing title.",
        args_model=WriteNoteArgs,
        fn=_write_note,
    ),
    Tool(
        name="remember",
        description="Store a preference or a fact. Conflicting memories are kept; pass supersedes to mark the older one.",
        args_model=RememberArgs,
        fn=_remember,
    ),
    Tool(
        name="recall",
        description="Search this agent's memories and notes.",
        args_model=RecallArgs,
        fn=_recall,
    ),
    Tool(
        name="calculate",
        description="Evaluate one arithmetic expression.",
        args_model=CalculateArgs,
        fn=_calculate,
    ),
]

CALCULATOR_TOOLS = [
    Tool(
        name="calculate",
        description="Evaluate one arithmetic expression.",
        args_model=CalculateArgs,
        fn=_calculate,
    )
]
