"""Chroma adapter: an embedded database, no server and no Docker.

By default the data lives in memory and disappears when the script ends. Pass `path`
(or set CHROMA_PATH in the scripts that read it) to keep it on disk.
"""

from collections.abc import Sequence

import chromadb
from chromadb.config import Settings

from rag.data import Chunk
from rag.store import Vector


class ChromaStore:
    name = "chroma"

    def __init__(self, collection: str = "course", path: str | None = None, reset: bool = True):
        settings = Settings(anonymized_telemetry=False)
        self._client = (
            chromadb.PersistentClient(path=path, settings=settings)
            if path
            else chromadb.EphemeralClient(settings=settings)
        )
        if reset and collection in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(collection)
        # Cosine distance, so the score is comparable with the other stores.
        self._collection = self._client.get_or_create_collection(
            collection, configuration={"hnsw": {"space": "cosine"}}
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[
                {"lesson": c.lesson, "lesson_title": c.lesson_title, "heading": c.heading} for c in chunks
            ],
        )

    def query(self, vector: Vector, k: int) -> list[tuple[Chunk, float]]:
        result = self._collection.query(
            query_embeddings=[list(vector)], n_results=k, include=["documents", "metadatas", "distances"]
        )
        rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
        return [
            (Chunk(id_, meta["lesson"], meta["lesson_title"], meta["heading"], doc), 1 - distance)
            for id_, doc, meta, distance in rows
        ]

    def close(self) -> None:
        pass
