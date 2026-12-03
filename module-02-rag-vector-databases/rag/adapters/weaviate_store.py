"""Weaviate adapter: bring your own vectors (no vectorizer module).

Needs the Docker service: docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
Host and ports from WEAVIATE_HOST, WEAVIATE_PORT, WEAVIATE_GRPC_PORT (defaults match the compose file).
"""

import os
from collections.abc import Sequence

import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.data import DataObject
from weaviate.classes.query import MetadataQuery
from weaviate.util import generate_uuid5

from rag.data import Chunk
from rag.store import Vector

_FIELDS = ("chunk_id", "lesson", "lesson_title", "heading", "text")


class WeaviateStore:
    name = "weaviate"

    def __init__(self, collection: str = "CourseChunks", reset: bool = True):
        self._client = weaviate.connect_to_local(
            host=os.getenv("WEAVIATE_HOST", "localhost"),
            port=int(os.getenv("WEAVIATE_PORT", "8090")),
            grpc_port=int(os.getenv("WEAVIATE_GRPC_PORT", "50051")),
        )
        if reset:
            self._client.collections.delete(collection)
        if not self._client.collections.exists(collection):
            self._client.collections.create(
                collection,
                # self_provided: Weaviate stores and indexes the vectors we send; it never embeds.
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE)
                ),
                properties=[Property(name=f, data_type=DataType.TEXT) for f in _FIELDS],
            )
        self._collection = self._client.collections.get(collection)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        objects = [
            DataObject(
                # A deterministic uuid from the chunk id makes a second insert replace the first.
                uuid=generate_uuid5(c.id),
                properties=dict(zip(_FIELDS, (c.id, c.lesson, c.lesson_title, c.heading, c.text))),
                vector=list(v),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        result = self._collection.data.insert_many(objects)
        if result.has_errors:
            raise RuntimeError(f"Weaviate rejected {len(result.errors)} objects: {result.errors}")

    def query(self, vector: Vector, k: int) -> list[tuple[Chunk, float]]:
        result = self._collection.query.near_vector(
            near_vector=list(vector), limit=k, return_metadata=MetadataQuery(distance=True)
        )
        return [
            (Chunk(*(o.properties[f] for f in _FIELDS)), 1 - o.metadata.distance) for o in result.objects
        ]

    def close(self) -> None:
        self._client.close()
