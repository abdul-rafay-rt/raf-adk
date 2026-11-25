# Architecture

raf-adk is a library plus two terminal agents. The library does not assume a web server. A process calls `Agent.run` with a user message and gets a `RunResult` back: text, stop reason, session id, run id, and the spans for that run.

```text
user message
    |
    v
Agent.run
    |-- load events (Postgres, or the in-process list)
    |-- append user message
    |
    +--> recall -------- Postgres full-text, and pgvector when enabled
    |-- assemble ------ instructions, recalled rows, recent messages
    |-- Model.complete  POST /v1/chat/completions
    |-- append assistant message
    |-- for each tool call:
    |       execute registered function
    |       append tool result in the same transaction as the tool's writes
    |-- stop on a final answer, max turns, tool-error limit, or model failure
    |
    +--> spans -------- recall, assemble, model, tool, stop
```

## Processes

| Piece | Role |
| --- | --- |
| `Agent` | The loop, the limits, and where events are appended. |
| `assemble` | Pure prompt construction. No I/O. |
| `Model` | The only HTTP adapter. Chat completions and, when asked, embeddings. |
| `ToolRegistry` | Schema export and execution. Validation and timeouts become tool results. |
| `PostgresMemory` | Pool, migrations, the event log, documents, recall, spans. |
| Desk agent | Six tools and `PostgresMemory.from_env()`. |
| Calculator agent | `calculate` only, `memory=None`. |

There is one model protocol: the OpenAI Chat Completions tool-calling API. There is one database. The kit does not detect whether Postgres is the compose container or a hosted server. Both are a `DATABASE_URL`.

## Schema `raf_adk`

Migrations live in `src/raf_adk/memory/sql` and are applied in filename order. `schema_migrations` records the filename. `001_core.sql` is always applied. `002_embeddings.sql` is applied only when `EMBEDDING_MODEL` is set.

`events.seq` and `spans.seq` are identities. `created_at` uses `clock_timestamp()`, and `seq` is what the reads order by, because several inserts in one transaction would otherwise share a timestamp.

A memory row is written in the same transaction as the tool-result event that caused it. `source_event_id` points at that event. Replacing a memory sets `superseded_by` on the older row. Recall filters those out. Conflicting rows are both kept until something supersedes one.

Documents are keyed by `(agent_name, title)`. Writing the same title updates the body. They are not files.

## Recall and assembly

Lexical recall is `plainto_tsquery` against `search_vector` on `memories` and `documents`. Memories are filtered by agent and user. Documents are filtered by agent. Superseded memories are excluded.

Semantic recall embeds the user text and runs `ORDER BY embedding <=> $1` on memories that have a vector. No HNSW index. At this size the exact scan is the implementation, and an index later would still be inside this database.

`merge_hits` normalizes each list by its top score, adds the scores for a row that appears in both, and keeps `RECALL_K` rows.

Assembly never sends the whole log. It sends the instructions, one system message of recalled rows, and the last 24 user, assistant, and tool messages. Tool-call audit events are not copied again; the assistant message already carries the calls. `model_error` and `run_stopped` stay in the log and out of the prompt.

## What is intentionally absent

No local durable store, no second model protocol, no tracing product, no MCP, no multi-agent delegation, no streaming UI, and no background job that extracts memories. A memory exists because `remember` or the runtime wrote it during the request.
