"""The VectorStore port. The pipeline depends on this protocol, never on a database client.

Every adapter in `rag/adapters/` implements it, so swapping Chroma for pgvector, Weaviate,
or Pinecone changes one constructor call and nothing else.
"""

from collections.abc import Sequence
from typing import Protocol

from rag.data import Chunk

Vector = Sequence[float]


class VectorStore(Protocol):
    name: str

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Insert or replace chunks with their vectors (same order, same length)."""
        ...

    def query(self, vector: Vector, k: int) -> list[tuple[Chunk, float]]:
        """Return the k nearest chunks with their cosine similarity, highest first."""
        ...

    def close(self) -> None:
        """Release connections. Safe to call on stores that hold none."""
        ...
