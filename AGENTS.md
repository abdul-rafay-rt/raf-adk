# How the desk agent runs

raf-adk is the runtime. The desk agent is one agent defined on it: instructions, six tools, and Postgres memory. A second agent, the calculator, uses the same loop with only `calculate` and `memory=None`. It writes nothing.

This note is the demo write-up. The code it names is the source a later Notion page should follow.

## The loop

One user message is one run. `Agent.run` in `src/raf_adk/loop.py` does the work.

1. Load the session's event log. With memory, that is `events` in Postgres. Without memory, it is a list on the agent that dies with the process.
2. Append the user message.
3. Until the model stops calling tools, or a limit fires:
   - Recall memories and notes for this agent and user when memory is on.
   - `assemble` builds the prompt: instructions, recalled rows, then the most recent messages.
   - `Model.complete` sends that prompt and the tool schemas.
   - Append the assistant message.
   - If there are no tool calls, the run succeeds with that text.
   - Otherwise each tool runs in order. The result, including a failure, is appended to the log. The model is called again.
4. Append a `run_stopped` event and a stop span.

Planning is not a separate planner. It is whatever the model does inside this loop before it picks a tool or a final answer. A desk turn that writes a note and then reads it shows both tool names in the spans before the final answer.

The limits are constants, not a guardrails product:

| Condition | What the run does |
| --- | --- |
| Assistant message with no tool calls | Succeeds with that text. |
| Tool calls | Runs them in order, appends each result, calls the model again. |
| Model turns reach `MAX_MODEL_TURNS` (8) | Stops and tells the user. |
| A tool raises, times out, is unknown, or gets invalid arguments | Appends an error result and lets the model answer, until the error budget is spent. |
| Tool errors reach `MAX_TOOL_ERRORS` (3) | Stops before another model call. Any later tool call in that same response is recorded as not executed, so the log stays valid for the next turn. |
| Model timeout or HTTP 5xx | `Model.complete` retries once. The second failure stops the run. |
| Model payload that cannot be parsed | Stops and records the parse error. HTTP 4xx is not retried. |

## The model call

`Model.complete` is the only function that builds a Chat Completions body and parses tool calls back. Roles inside the kit are `system`, `user`, `assistant`, and `tool`. The adapter maps those onto the HTTP API. Embeddings, when `EMBEDDING_MODEL` is set, use the same base URL and API key at `/v1/embeddings`.

Ollama is not special-cased. Point `MODEL_BASE_URL` at `http://localhost:11434/v1` or at any other OpenAI-compatible host.

## Tools

A tool is a name, a description, a pydantic argument model, and an async function. `ToolRegistry` exposes the name, description, and JSON Schema. Only registered tools run. Arguments are validated first. The function receives the session id, agent name, user id, and the memory handle. It does not receive the model client.

Desk tools, in `src/raf_adk/builtin_tools.py`:

| Tool | What it does |
| --- | --- |
| `list_notes` | Lists document titles for this agent. |
| `read_note` | Reads one document body by exact title. A missing title is a tool error. |
| `write_note` | Inserts a document or replaces the body of an existing title. |
| `remember` | Inserts a `note` or `preference` memory. Pass `supersedes` to mark an older row as replaced. Both rows stay. |
| `recall` | Searches memories and documents. The loop also recalls on its own before each model call. |
| `calculate` | Arithmetic only: numbers, parentheses, and `+ - * / // % **`. Anything else is a tool error. The calculator agent has this tool and no others. |

Note tools read and write the `documents` table. They do not take a filesystem path.

A tool and its log row share one database transaction. `remember` or `write_note` and the tool-result event commit together. If the tool fails, that transaction rolls back, so a half-written note does not survive, and a new transaction records the error result.

## Memory

Memory is off until `PostgresMemory` is constructed from `DATABASE_URL` and `setup()` has run. `setup()` opens an asyncpg pool, creates schema `raf_adk`, and applies `src/raf_adk/memory/sql` in order. `002_embeddings.sql` runs only when `EMBEDDING_MODEL` is set. It creates the `vector` extension and adds a nullable `embedding` column on `memories`.

Tables:

| Table | What it stores |
| --- | --- |
| `sessions` | Session id, agent name, user id, created time. |
| `events` | Append-only log. Kinds: user message, assistant message, tool call, tool result, model error, run stopped. `seq` orders rows even when timestamps tie. |
| `memories` | A note or preference, full-text vector, optional embedding, source event, and `superseded_by`. |
| `documents` | Agent-authored notes: title, body, full-text vector. |
| `spans` | One row per recall, assembly, model call, tool call, and stop. |

The event log is the session. A new process with the same `DATABASE_URL` and session id loads those events and continues. The default user id is `local`, so a single-user demo needs no extra config. A session id belongs to one agent and one user.

Recall runs inside the request, before each model call. There is no background worker.

With only `DATABASE_URL`, recall is full-text search over this agent's memories and documents. Superseded memories are skipped. Results are newest and best rank first, capped at `RECALL_K` (8).

With `EMBEDDING_MODEL`, the same query is embedded and memories are ordered by pgvector cosine distance (`ORDER BY embedding <=> $1`). That is an exact nearest neighbor scan. Documents stay on full-text search; only memories have an embedding. The two lists are merged by adding their normalized scores and the cap is applied again. If the embedding request fails, the lexical hits are kept and the recall span records the error.

`assemble` in `src/raf_adk/assemble.py` is a pure function: instructions, then a recalled-context message, then at most `RECENT_MESSAGES` (24) conversation messages. Older events stay in `events`. A long tool result is stored in full on the event and truncated in the prompt, with the event id left in the text. The assemble span records the included and omitted event ids. The recall span and the model span record the memory and document ids that entered the prompt.

## Traces

Every model call, tool call, recall, and stop is a span. The desk agent prints them after each turn. `python -m raf_adk.trace RUN_ID` prints them again from Postgres. A run that read a note looks like this in shape, with real ids and timings filled in by the process:

```text
run <run id>
recall memories=- documents=<document id>
assemble included=<event ids> omitted=-
model turn=1 latency_ms=... prompt_tokens=... completion_tokens=...
tool name=list_notes latency_ms=...
model turn=2 latency_ms=...
tool name=read_note latency_ms=...
model turn=3 latency_ms=...
stop reason=completed
```

Token counts appear when the server returned them. A missing note puts `error=` on the tool span and the following model turn still completes. The stop reason is `completed` unless a limit or a model failure ended the run.

## Demo to walk

1. Start Postgres, export the four environment variables, and run `python examples/desk_agent.py`.
2. State a preference, for example "I prefer short answers." The model should call `remember`. The recall on the next turn can see it, and `memories` has the row.
3. Ask for a note that is not there yet, then ask the agent to write one and summarize it. The trace should show `write_note` and `read_note` before the final answer.
4. Ask for a title that does not exist. `read_note` returns an error, the process stays up, the model answers, and the tool span has the error.
5. Quit. Export the printed `SESSION_ID` and start the process again. Ask what the preference was. The event log and the memory row are still in Postgres. The project directory still has no `raf.db` and no note files.
6. In another terminal, `python examples/calculator_agent.py` with the same environment. It answers arithmetic through `calculate` and inserts no session, event, or span rows.

## Decisions that matter

The runtime is shaped like something you would keep: one Postgres schema for sessions, events, documents, memories, and traces. A laptop demo uses that database, not a file we would later throw away. Semantic search is another column in that database, not a second product. The model is one HTTP adapter, not a vendor SDK. Two agents share `Agent.run`, which is the evidence that the kit is not a single application.

`docs/decisions.md` records the choices, including the ones made while building the loop.
