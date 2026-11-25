"""Limits that are part of the runtime, not configuration."""

MAX_MODEL_TURNS = 8
# The error that reaches this count stops the run before another model call.
MAX_TOOL_ERRORS = 3
RECALL_K = 8
RECENT_MESSAGES = 24
TOOL_RESULT_PROMPT_CHARS = 2_000
RECALL_TEXT_CHARS = 500
TOOL_TIMEOUT_SECONDS = 30.0
MODEL_TIMEOUT_SECONDS = 120.0
POOL_MAX_SIZE = 4
DEFAULT_USER_ID = "local"
SCHEMA = "raf_adk"
