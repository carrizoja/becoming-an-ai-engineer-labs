"""One contract test per adapter, against the live service.

Run: uv run pytest module-02-rag-vector-databases/tests
pgvector and Weaviate need the Docker services; Pinecone needs PINECONE_API_KEY. A store
that cannot be reached is skipped with the reason, never reported as a pass.
"""

import pytest

from rag.adapters import FACTORIES
from rag.data import Chunk

CHUNKS = [
    Chunk("t--north--0", "test", "Test", "North", "points north"),
    Chunk("t--east--0", "test", "Test", "East", "points east"),
    Chunk("t--up--0", "test", "Test", "Up", "points up"),
]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _open(name: str):
    if name == "chroma":
        from rag.adapters.chroma_store import ChromaStore

        return ChromaStore(collection="adapter_test")
    if name == "pgvector":
        from rag.adapters.pgvector_store import PgvectorStore

        return PgvectorStore(table="adapter_test")
    if name == "weaviate":
        from rag.adapters.weaviate_store import WeaviateStore

        return WeaviateStore(collection="AdapterTest")
    from rag.adapters.pinecone_store import PineconeStore

    return PineconeStore(index="adapter-test")


@pytest.mark.parametrize("name", list(FACTORIES))
def test_nearest_chunk_comes_back_first(name):
    try:
        store = _open(name)
    except Exception as error:
        pytest.skip(f"{name} unavailable: {error}")
    try:
        store.upsert(CHUNKS, VECTORS)
        hits = store.query([0.1, 0.9, 0.05], k=3)
        assert [chunk.id for chunk, _ in hits][0] == "t--east--0"
        assert hits[0][0] == CHUNKS[1]
        scores = [score for _, score in hits]
        assert scores == sorted(scores, reverse=True)
        assert len(hits) == 3
    finally:
        store.close()
