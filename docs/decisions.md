# Decisions

The kit exists so the loop, the tool call, and the memory query are code we can read. These are the choices that follow from that, including the ones made while implementing the spec.

| Topic | Decision |
| --- | --- |
| Purpose | Learn how an agent runs by writing the runtime and one real agent, plus a second agent that proves the loop is shared. |
| Shape | Postgres for sessions, events, memories, and traces. No durable stand-in that a later version would have to replace. |
| Memory switch | `DATABASE_URL` enables the schema, the log, lexical recall, and spans. Absent credentials mean `memory=None` and process-local state only. |
| Semantic recall | Optional `EMBEDDING_MODEL` on the same base URL. Vectors live in a `vector` column on `memories` in this database. |
| Notebook | Not in this schema. A titled notebook belongs to the agent that uses it. |
| Model | One HTTP client for Chat Completions. No vendor SDK. Ollama is an environment value, not a code path. |
| Demo | Terminal programs in `examples/`. The library does not bind to a host. |
| Out of this version | MCP, multi-agent delegation, a guardrails product, streaming, a web server, background extraction, RACE / CAEC, a separate trace product, a separate vector database. |

## While building

**Ordering column.** `created_at` defaults to `clock_timestamp()`, and `events` and `spans` also have an identity `seq`. Reads order by `seq`. A tool-call row and its tool-result row are inserted in one transaction, and a timestamp alone can tie.

**One transaction per tool.** The loop opens a transaction, inserts the tool-call and tool-result events, runs the tool, and commits. `remember` uses that same connection. A tool that owns its own table uses `PostgresMemory.connection()` and joins the same transaction. If the tool returns an error or raises, the transaction rolls back, including any memory it wrote, and a second transaction stores the error result. The failure is visible in the log. The partial write is not.

**Error budget.** Tool errors are stored and the model is called again until the count reaches `MAX_TOOL_ERRORS` (3). That error stops the run before another model call. If the same response still had tool calls left, those calls are not executed. An error result is still appended for each of them so the next turn does not send an assistant tool call with no matching tool message.

**Recall merge.** Lexical and semantic hits are separate SQL queries. Python normalizes each list by its best score and adds the two numbers when a row is in both. The result is still capped at 8. An embedding HTTP failure does not drop the lexical hits; the recall span records the error and the model call continues.

**Exact nearest neighbor.** Semantic order is `embedding <=> query` with no HNSW index. An index would be a later migration in this database, not a new system.

**Embeddings are written on `remember`.** The query embedding is useless unless the stored rows have vectors. `remember` embeds the text when `EMBEDDING_MODEL` is set. Rows written before that setting existed stay lexical-only because their embedding is null, and the vector query skips nulls.

**Assembly truncates, storage does not.** Tool results and recalled text are capped in the prompt. The event payload keeps the full text, with an id in the prompt so a later tool call can load the row.

**No local fallback.** If `DATABASE_URL` is missing, `PostgresMemory.from_env` fails. Agents that should not remember are constructed with `memory=None`. The kit does not open SQLite, create `raf.db`, or write notes to disk.

**Python.** The project targets 3.12, the version named in the spec. The syntax is the 3.12 baseline. A newer interpreter is fine. Dependencies are pydantic v2, httpx, asyncpg, pytest, and pytest-asyncio. No LangChain, LangGraph, LiteLLM, or vendor SDK.
