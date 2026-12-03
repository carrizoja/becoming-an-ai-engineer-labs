"""Pinecone adapter: a hosted serverless index on the free tier, with your own key.

Set PINECONE_API_KEY (from https://app.pinecone.io). The index is created on first use
(serverless, aws us-east-1, cosine) and named by PINECONE_INDEX.
"""

import os
import time
from collections.abc import Sequence

from pinecone import Pinecone, ServerlessSpec

from rag.data import Chunk
from rag.store import Vector

NAMESPACE = "module-02"


class PineconeStore:
    name = "pinecone"

    def __init__(self, index: str | None = None, reset: bool = True):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is not set")
        self._pc = Pinecone(api_key=api_key)
        self._index_name = index or os.getenv("PINECONE_INDEX", "ai-engineer-course-rag")
        self._reset = reset
        self._index = None

    def _open(self, dimensions: int):
        # The dimension is fixed when the index is created, so creation waits for the first upsert.
        if not self._pc.has_index(self._index_name):
            self._pc.create_index(
                name=self._index_name,
                dimension=dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        index = self._pc.Index(self._index_name)
        if self._reset and NAMESPACE in index.describe_index_stats().get("namespaces", {}):
            index.delete(delete_all=True, namespace=NAMESPACE)
        return index

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if self._index is None:
            self._index = self._open(len(vectors[0]))
        records = [
            {
                "id": c.id,
                "values": list(v),
                "metadata": {"lesson": c.lesson, "lesson_title": c.lesson_title, "heading": c.heading, "text": c.text},
            }
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self._index.upsert(vectors=records, namespace=NAMESPACE, batch_size=50, show_progress=False)
        # Pinecone is eventually consistent: wait until the new records are searchable.
        for _ in range(60):
            stats = self._index.describe_index_stats()
            if stats.get("namespaces", {}).get(NAMESPACE, {}).get("vector_count", 0) >= len(records):
                return
            time.sleep(1)
        raise TimeoutError("Pinecone did not report the upserted vectors within 60 seconds")

    def query(self, vector: Vector, k: int) -> list[tuple[Chunk, float]]:
        if self._index is None:
            self._index = self._pc.Index(self._index_name)
        result = self._index.query(vector=list(vector), top_k=k, include_metadata=True, namespace=NAMESPACE)
        return [
            (
                Chunk(m.id, m.metadata["lesson"], m.metadata["lesson_title"], m.metadata["heading"], m.metadata["text"]),
                float(m.score),
            )
            for m in result.matches
        ]

    def close(self) -> None:
        pass
