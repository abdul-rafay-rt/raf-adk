"""Postgres pool, migrations, event log, documents, recall, and spans.

There is no local-file memory. `DATABASE_URL` is the switch. `EMBEDDING_MODEL`
adds pgvector recall in this same database.
"""

import json
import math
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import asyncpg

from raf_adk.errors import ConfigError, ModelError, RafAdkError
from raf_adk.limits import POOL_MAX_SIZE, RECALL_K
from raf_adk.types import Document, Event, EventKind, RecallHit, Span

SQL_DIR = Path(__file__).resolve().parent / "sql"
_current: ContextVar[asyncpg.Connection | None] = ContextVar("raf_adk_connection", default=None)


@dataclass
class Recall:
    hits: list[RecallHit]
    error: str | None = None


class PostgresMemory:
    def __init__(
        self,
        database_url: str,
        *,
        embedding_model: str | None = None,
        model: Any = None,
    ) -> None:
        if not database_url:
            raise ConfigError("missing DATABASE_URL")
        self.database_url = database_url
        self.embedding_model = embedding_model or None
        self.model = model
        self._pool: asyncpg.Pool | None = None

    @classmethod
    def from_env(cls) -> "PostgresMemory":
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise ConfigError("missing DATABASE_URL")
        embedding_model = os.environ.get("EMBEDDING_MODEL") or None
        model = None
        if embedding_model:
            from raf_adk.model import Model

            model = Model.from_env()
        return cls(database_url, embedding_model=embedding_model, model=model)

    async def setup(self) -> None:
        """Open the pool, create schema raf_adk, and apply migrations."""
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.database_url,
                min_size=1,
                max_size=POOL_MAX_SIZE,
            )
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                CREATE SCHEMA IF NOT EXISTS raf_adk;
                CREATE TABLE IF NOT EXISTS raf_adk.schema_migrations (
                    version text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT clock_timestamp()
                )
                """
            )
            for path in self._migration_paths():
                applied = await conn.fetchval(
                    "SELECT 1 FROM raf_adk.schema_migrations WHERE version = $1",
                    path.name,
                )
                if applied:
                    continue
                async with conn.transaction():
                    await conn.execute(path.read_text())
                    await conn.execute(
                        "INSERT INTO raf_adk.schema_migrations (version) VALUES ($1)",
                        path.name,
                    )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def transaction(self):
        """Run the block on one connection. A raised error rolls the block back."""
        if _current.get() is not None:
            raise RuntimeError("a memory transaction is already open")
        pool = self._require_pool()
        async with pool.acquire() as conn:
            token = _current.set(conn)
            try:
                async with conn.transaction():
                    yield conn
            finally:
                _current.reset(token)

    async def ensure_session(
        self,
        session_id: UUID | None,
        agent_name: str,
        user_id: str,
    ) -> tuple[UUID, str]:
        session_id = session_id or uuid4()
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT agent_name, user_id FROM raf_adk.sessions WHERE id = $1",
                session_id,
            )
            if row is None:
                await conn.execute(
                    """
                    INSERT INTO raf_adk.sessions (id, agent_name, user_id)
                    VALUES ($1, $2, $3)
                    """,
                    session_id,
                    agent_name,
                    user_id,
                )
                return session_id, user_id
        if row["agent_name"] != agent_name or row["user_id"] != user_id:
            raise ConfigError(
                f"session {session_id} belongs to agent {row['agent_name']} user {row['user_id']}"
            )
        return session_id, str(row["user_id"])

    async def get_session(self, session_id: UUID) -> tuple[str, str] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT agent_name, user_id FROM raf_adk.sessions WHERE id = $1",
                session_id,
            )
        if row is None:
            return None
        return str(row["agent_name"]), str(row["user_id"])

    async def append_event(
        self,
        session_id: UUID,
        kind: EventKind | str,
        payload: dict[str, Any],
        *,
        event_id: UUID | None = None,
    ) -> UUID:
        event_id = event_id or uuid4()
        kind_value = kind.value if isinstance(kind, EventKind) else kind
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO raf_adk.events (id, session_id, kind, payload)
                VALUES ($1, $2, $3, $4::jsonb)
                """,
                event_id,
                session_id,
                kind_value,
                json.dumps(payload),
            )
        return event_id

    async def update_event_payload(self, event_id: UUID, payload: dict[str, Any]) -> None:
        async with self._connection() as conn:
            await conn.execute(
                "UPDATE raf_adk.events SET payload = $2::jsonb WHERE id = $1",
                event_id,
                json.dumps(payload),
            )

    async def load_events(self, session_id: UUID) -> list[Event]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT id, session_id, kind, payload, created_at
                FROM raf_adk.events
                WHERE session_id = $1
                ORDER BY seq
                """,
                session_id,
            )
        return [
            Event(
                id=row["id"],
                session_id=row["session_id"],
                kind=EventKind(row["kind"]),
                payload=_object(row["payload"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def remember(
        self,
        *,
        agent_name: str,
        user_id: str,
        kind: str,
        text: str,
        source_event_id: UUID | None,
        supersedes: UUID | None = None,
    ) -> UUID:
        memory_id = uuid4()
        embedding = await self._embed(text) if self.embedding_model else None
        if _current.get() is None:
            async with self.transaction():
                await self._insert_memory(
                    memory_id, agent_name, user_id, kind, text, source_event_id, embedding, supersedes
                )
            return memory_id
        await self._insert_memory(
            memory_id, agent_name, user_id, kind, text, source_event_id, embedding, supersedes
        )
        return memory_id

    async def _insert_memory(
        self,
        memory_id: UUID,
        agent_name: str,
        user_id: str,
        kind: str,
        text: str,
        source_event_id: UUID | None,
        embedding: str | None,
        supersedes: UUID | None,
    ) -> None:
        async with self._connection() as conn:
            if embedding is None:
                await conn.execute(
                    """
                    INSERT INTO raf_adk.memories
                        (id, agent_name, user_id, kind, text, source_event_id)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    memory_id,
                    agent_name,
                    user_id,
                    kind,
                    text,
                    source_event_id,
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO raf_adk.memories
                        (id, agent_name, user_id, kind, text, source_event_id, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::vector)
                    """,
                    memory_id,
                    agent_name,
                    user_id,
                    kind,
                    text,
                    source_event_id,
                    embedding,
                )
            if supersedes is not None:
                status = await conn.execute(
                    """
                    UPDATE raf_adk.memories
                    SET superseded_by = $1
                    WHERE id = $2
                      AND agent_name = $3
                      AND user_id = $4
                      AND superseded_by IS NULL
                      AND id <> $1
                    """,
                    memory_id,
                    supersedes,
                    agent_name,
                    user_id,
                )
                if status != "UPDATE 1":
                    raise ValueError(f"memory {supersedes} cannot be superseded")

    async def write_document(self, agent_name: str, title: str, body: str) -> UUID:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO raf_adk.documents (id, agent_name, title, body)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (agent_name, title)
                DO UPDATE SET body = EXCLUDED.body, updated_at = clock_timestamp()
                RETURNING id
                """,
                uuid4(),
                agent_name,
                title,
                body,
            )
        if row is None:
            raise RafAdkError("document write did not return an id")
        return row["id"]

    async def list_documents(self, agent_name: str) -> list[Document]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT id, agent_name, title, body, created_at, updated_at
                FROM raf_adk.documents
                WHERE agent_name = $1
                ORDER BY updated_at DESC, title
                """,
                agent_name,
            )
        return [_document(row) for row in rows]

    async def read_document(self, agent_name: str, title: str) -> Document | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, agent_name, title, body, created_at, updated_at
                FROM raf_adk.documents
                WHERE agent_name = $1 AND title = $2
                """,
                agent_name,
                title,
            )
        if row is None:
            return None
        return _document(row)

    async def recall(self, agent_name: str, user_id: str, query: str, k: int = RECALL_K) -> Recall:
        """Lexical recall, plus exact nearest-neighbor recall when embeddings are on."""
        search_text = query.strip()[:2000]
        if not search_text:
            return Recall(hits=[])
        lexical = await self._lexical(agent_name, user_id, search_text, k)
        if not self.embedding_model:
            return Recall(hits=lexical[:k])
        try:
            vector = await self._embed(search_text)
        except ModelError as exc:
            return Recall(hits=lexical[:k], error=str(exc))
        if vector is None:
            raise ConfigError("EMBEDDING_MODEL is set but no model client was provided")
        semantic = await self._semantic(agent_name, user_id, vector, k)
        return Recall(hits=merge_hits(lexical, semantic, k))

    async def write_span(self, span: Span) -> None:
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO raf_adk.spans (
                    id, run_id, session_id, name, payload, latency_ms,
                    prompt_tokens, completion_tokens, error
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8, $9)
                """,
                span.id,
                span.run_id,
                span.session_id,
                span.name,
                json.dumps(span.payload),
                span.latency_ms,
                span.prompt_tokens,
                span.completion_tokens,
                span.error,
            )

    async def spans_for_run(self, run_id: UUID) -> list[Span]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT id, run_id, session_id, name, payload, latency_ms,
                       prompt_tokens, completion_tokens, error, created_at
                FROM raf_adk.spans
                WHERE run_id = $1
                ORDER BY seq
                """,
                run_id,
            )
        return [
            Span(
                id=row["id"],
                run_id=row["run_id"],
                session_id=row["session_id"],
                name=row["name"],
                payload=_object(row["payload"]),
                latency_ms=row["latency_ms"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                error=row["error"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def _migration_paths(self) -> list[Path]:
        paths = sorted(SQL_DIR.glob("*.sql"))
        if self.embedding_model:
            return paths
        return [path for path in paths if not path.name.startswith("002_")]

    def _require_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise ConfigError("PostgresMemory.setup() has not been called")
        return self._pool

    @asynccontextmanager
    async def _connection(self):
        current = _current.get()
        if current is not None:
            yield current
            return
        async with self._require_pool().acquire() as conn:
            yield conn

    async def _embed(self, text: str) -> str | None:
        if not self.embedding_model:
            return None
        if self.model is None:
            raise ConfigError("EMBEDDING_MODEL is set but no model client was provided")
        vector = await self.model.embed(text, model=self.embedding_model)
        return _vector_literal(vector)

    async def _lexical(self, agent_name: str, user_id: str, query: str, k: int) -> list[RecallHit]:
        async with self._connection() as conn:
            memories = await conn.fetch(
                """
                WITH q AS (SELECT plainto_tsquery('english', $1) AS query)
                SELECT m.id, m.kind, m.text, ts_rank(m.search_vector, q.query) AS score
                FROM raf_adk.memories m
                CROSS JOIN q
                WHERE m.agent_name = $2
                  AND m.user_id = $3
                  AND m.superseded_by IS NULL
                  AND m.search_vector @@ q.query
                ORDER BY score DESC, m.created_at DESC
                LIMIT $4
                """,
                query,
                agent_name,
                user_id,
                k,
            )
            documents = await conn.fetch(
                """
                WITH q AS (SELECT plainto_tsquery('english', $1) AS query)
                SELECT d.id, d.title, d.body, ts_rank(d.search_vector, q.query) AS score
                FROM raf_adk.documents d
                CROSS JOIN q
                WHERE d.agent_name = $2
                  AND d.search_vector @@ q.query
                ORDER BY score DESC, d.updated_at DESC
                LIMIT $3
                """,
                query,
                agent_name,
                k,
            )
        hits = [
            RecallHit(
                source="memory",
                id=row["id"],
                kind=row["kind"],
                text=row["text"],
                score=float(row["score"]),
            )
            for row in memories
        ]
        hits.extend(
            RecallHit(
                source="document",
                id=row["id"],
                title=row["title"],
                text=row["body"],
                score=float(row["score"]),
            )
            for row in documents
        )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]

    async def _semantic(
        self,
        agent_name: str,
        user_id: str,
        vector: str,
        k: int,
    ) -> list[RecallHit]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT id, kind, text, (embedding <=> $1::vector) AS distance
                FROM raf_adk.memories
                WHERE agent_name = $2
                  AND user_id = $3
                  AND superseded_by IS NULL
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT $4
                """,
                vector,
                agent_name,
                user_id,
                k,
            )
        return [
            RecallHit(
                source="memory",
                id=row["id"],
                kind=row["kind"],
                text=row["text"],
                score=1 / (1 + float(row["distance"])),
            )
            for row in rows
        ]


def merge_hits(lexical: list[RecallHit], semantic: list[RecallHit], k: int) -> list[RecallHit]:
    """Add normalized lexical and semantic scores, then keep the top k rows."""

    def normalized(hits: list[RecallHit]) -> dict[tuple[str, UUID], float]:
        if not hits:
            return {}
        peak = max(hit.score for hit in hits)
        if peak <= 0:
            return {(hit.source, hit.id): 0.0 for hit in hits}
        return {(hit.source, hit.id): hit.score / peak for hit in hits}

    lexical_scores = normalized(lexical)
    semantic_scores = normalized(semantic)
    chosen: dict[tuple[str, UUID], RecallHit] = {}
    for hit in [*lexical, *semantic]:
        chosen.setdefault((hit.source, hit.id), hit)
    merged: list[RecallHit] = []
    for key, hit in chosen.items():
        score = lexical_scores.get(key, 0.0) + semantic_scores.get(key, 0.0)
        merged.append(hit.model_copy(update={"score": score}))
    merged.sort(key=lambda hit: hit.score, reverse=True)
    return merged[:k]


def _vector_literal(values: list[float]) -> str:
    if not values:
        raise ConfigError("embedding was empty")
    parts: list[str] = []
    for value in values:
        number = float(value)
        if not math.isfinite(number):
            raise ConfigError("embedding is not finite")
        parts.append(format(number, ".8g"))
    return "[" + ",".join(parts) + "]"


def _object(value: Any) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise RafAdkError("expected a JSON object")
    return parsed


def _document(row: asyncpg.Record) -> Document:
    return Document(
        id=row["id"],
        agent_name=row["agent_name"],
        title=row["title"],
        body=row["body"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
