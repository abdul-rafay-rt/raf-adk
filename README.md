# raf-adk

raf-adk is a small agent runtime. You define an agent with instructions, tools, and limits. The runtime runs the loop. Memory is a kit feature: set `DATABASE_URL` and session events, notes, memories, and traces go to PostgreSQL. There is no local database file and no second vector store.

The loop is `Agent.run` in `src/raf_adk/loop.py`. The model call is `Model.complete` in `src/raf_adk/model.py`. The recall queries are `PostgresMemory._lexical` and `PostgresMemory._semantic` in `src/raf_adk/memory/postgres.py`.

## Install

Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Start Postgres 16 with pgvector:

```bash
docker compose up -d
```

The role in `DATABASE_URL` must be allowed to create schema `raf_adk`. When embeddings are on, it must also be allowed to create the `vector` extension. The compose file's `raf` user can do both.

## Environment

Required for the desk agent:

```bash
export DATABASE_URL=postgresql://raf:raf@localhost:5432/raf_adk
export MODEL_BASE_URL=http://localhost:11434/v1
export MODEL_API_KEY=ollama
export MODEL_NAME=<a model that supports tool calling>
```

`EMBEDDING_MODEL` is optional. Leave it unset and recall is Postgres full-text search. Set it to a model id served by `MODEL_BASE_URL` at `/v1/embeddings` and recall also uses pgvector in the same database.

```bash
export EMBEDDING_MODEL=nomic-embed-text
```

Pool size, the recall cap, and the schema name `raf_adk` are constants in `src/raf_adk/limits.py`. They are not environment variables.

If `DATABASE_URL` is unset, an agent constructed with `memory=None` still runs. That state lives in the process and is discarded on exit. The kit does not create a SQLite file, a JSON memory file, or a notes directory.

Changing `MODEL_BASE_URL`, `MODEL_API_KEY`, and `MODEL_NAME` points the same client at any OpenAI-compatible chat endpoint. Ollama is only the default in the example above.

## Run the agents

Desk agent, with memory:

```bash
python examples/desk_agent.py
```

The process prints a session id. Export it before a later run to continue the same conversation:

```bash
export SESSION_ID=<the printed uuid>
python examples/desk_agent.py
```

Each turn prints the reply and the spans for that run. To print a run again after the process has exited:

```bash
python -m raf_adk.trace <run id>
```

Calculator agent, same loop, no memory, no database writes:

```bash
python examples/calculator_agent.py
```

## Tests

The tests that touch memory need the database from `docker compose`:

```bash
export DATABASE_URL=postgresql://raf:raf@localhost:5432/raf_adk
pytest
```

Unit tests for the model adapter, assembly, the loop limits, and arithmetic do not need Postgres.

## Layout

```text
src/raf_adk/loop.py            Agent.run
src/raf_adk/model.py           Model.complete
src/raf_adk/assemble.py        assemble
src/raf_adk/tools.py           tool registry
src/raf_adk/builtin_tools.py   notes, memory, calculate
src/raf_adk/memory/postgres.py pool, writes, recall, spans
src/raf_adk/memory/sql/        ordered migrations
examples/desk_agent.py
examples/calculator_agent.py
```

`AGENTS.md` is the walkthrough of the loop, tools, memory, and errors. `docs/architecture.md` and `docs/decisions.md` are the longer notes.
