"""pgvector adapter: vectors in a Postgres table, searched with SQL.

Needs the Docker service: docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
Connection string from PG_URL (default matches the compose file).
"""

import os
from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from rag.data import Chunk
from rag.store import Vector

PG_URL = os.getenv("PG_URL", f"postgresql://rag:rag@localhost:{os.getenv('PG_PORT', '5433')}/rag")


class PgvectorStore:
    name = "pgvector"

    def __init__(self, table: str = "course_chunks", url: str = PG_URL, reset: bool = True):
        if not table.isidentifier():
            raise ValueError(f"Invalid table name: {table!r}")
        self._table = table
        self._conn = psycopg.connect(url, autocommit=True, connect_timeout=5)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        if reset:
            self._conn.execute(f"DROP TABLE IF EXISTS {table}")

    def _create_table(self, dimensions: int) -> None:
        # The column type fixes the dimension, so the table is created on the first upsert.
        self._conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {self._table} (
                id text PRIMARY KEY,
                lesson text NOT NULL,
                lesson_title text NOT NULL,
                heading text NOT NULL,
                text text NOT NULL,
                embedding vector({dimensions}) NOT NULL
            )"""
        )
        # HNSW index for cosine distance (the <=> operator). Exact search would also be
        # instant at this size; the index is what you would add for a real corpus.
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS {self._table}_embedding_idx "
            f"ON {self._table} USING hnsw (embedding vector_cosine_ops)"
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        self._create_table(len(vectors[0]))
        with self._conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self._table} (id, lesson, lesson_title, heading, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET lesson = EXCLUDED.lesson,
                        lesson_title = EXCLUDED.lesson_title, heading = EXCLUDED.heading,
                        text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                [
                    (c.id, c.lesson, c.lesson_title, c.heading, c.text, np.array(v, dtype=np.float32))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def query(self, vector: Vector, k: int) -> list[tuple[Chunk, float]]:
        rows = self._conn.execute(
            f"""SELECT id, lesson, lesson_title, heading, text, 1 - (embedding <=> %s) AS score
                FROM {self._table} ORDER BY embedding <=> %s LIMIT %s""",
            (np.array(vector, dtype=np.float32), np.array(vector, dtype=np.float32), k),
        ).fetchall()
        return [(Chunk(*row[:5]), float(row[5])) for row in rows]

    def close(self) -> None:
        self._conn.close()
