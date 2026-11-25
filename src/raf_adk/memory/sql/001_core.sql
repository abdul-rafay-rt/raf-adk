-- Core schema. Applied on every setup. No embedding column: that arrives only
-- when EMBEDDING_MODEL is set and 002_embeddings.sql runs.
CREATE SCHEMA IF NOT EXISTS raf_adk;

CREATE TABLE IF NOT EXISTS raf_adk.schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS raf_adk.sessions (
    id uuid PRIMARY KEY,
    agent_name text NOT NULL,
    user_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- seq orders rows inside one transaction. clock_timestamp() can tie.
CREATE TABLE IF NOT EXISTS raf_adk.events (
    seq bigint GENERATED ALWAYS AS IDENTITY,
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES raf_adk.sessions (id),
    kind text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX IF NOT EXISTS events_session_seq_idx
    ON raf_adk.events (session_id, seq);

CREATE TABLE IF NOT EXISTS raf_adk.memories (
    id uuid PRIMARY KEY,
    agent_name text NOT NULL,
    user_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('note', 'preference')),
    text text NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    source_event_id uuid REFERENCES raf_adk.events (id),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    superseded_by uuid REFERENCES raf_adk.memories (id)
);

CREATE INDEX IF NOT EXISTS memories_search_idx
    ON raf_adk.memories USING gin (search_vector);

CREATE INDEX IF NOT EXISTS memories_owner_idx
    ON raf_adk.memories (agent_name, user_id);

CREATE TABLE IF NOT EXISTS raf_adk.documents (
    id uuid PRIMARY KEY,
    agent_name text NOT NULL,
    title text NOT NULL,
    body text NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || body)) STORED,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (agent_name, title)
);

CREATE INDEX IF NOT EXISTS documents_search_idx
    ON raf_adk.documents USING gin (search_vector);

CREATE TABLE IF NOT EXISTS raf_adk.spans (
    seq bigint GENERATED ALWAYS AS IDENTITY,
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL,
    session_id uuid NOT NULL REFERENCES raf_adk.sessions (id),
    name text NOT NULL,
    payload jsonb NOT NULL DEFAULT '{}'::jsonb,
    latency_ms integer,
    prompt_tokens integer,
    completion_tokens integer,
    error text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX IF NOT EXISTS spans_run_seq_idx
    ON raf_adk.spans (run_id, seq);
