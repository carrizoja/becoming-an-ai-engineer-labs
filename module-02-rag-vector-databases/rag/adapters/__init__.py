"""Adapters for the VectorStore port, and a helper that opens whichever stores are available."""

import os
from collections.abc import Callable, Iterator

from rag.store import VectorStore

COMPOSE_HINT = "start it with: docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d"


def _chroma() -> VectorStore:
    from rag.adapters.chroma_store import ChromaStore

    return ChromaStore()


def _pgvector() -> VectorStore:
    from rag.adapters.pgvector_store import PgvectorStore

    return PgvectorStore()


def _weaviate() -> VectorStore:
    from rag.adapters.weaviate_store import WeaviateStore

    return WeaviateStore()


def _pinecone() -> VectorStore:
    from rag.adapters.pinecone_store import PineconeStore

    return PineconeStore()


FACTORIES: dict[str, Callable[[], VectorStore]] = {
    "chroma": _chroma,
    "pgvector": _pgvector,
    "weaviate": _weaviate,
    "pinecone": _pinecone,
}


def open_stores(names: list[str] | None = None) -> Iterator[tuple[str, VectorStore | None, str]]:
    """Yield (name, store, "") for each store that opens, or (name, None, reason) when it cannot.

    Pinecone without PINECONE_API_KEY and Docker services that are not running are skipped,
    not fatal: the exercises compare whatever is available.
    """
    for name in names or list(FACTORIES):
        if name == "pinecone" and not os.getenv("PINECONE_API_KEY"):
            yield name, None, "skipped: set PINECONE_API_KEY to run it (free key at https://app.pinecone.io)"
            continue
        try:
            yield name, FACTORIES[name](), ""
        except Exception as error:  # The reason is printed; reading it is how you fix the setup.
            hint = f" ({COMPOSE_HINT})" if name in ("pgvector", "weaviate") else ""
            yield name, None, f"skipped: could not connect: {str(error).splitlines()[0][:120]}{hint}"
