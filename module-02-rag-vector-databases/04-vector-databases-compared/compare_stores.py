"""Vector databases compared: the same chunks, vectors, and questions through every store.

Start the Docker services first (pgvector and Weaviate):
    docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
Run (Ollama, free):
    uv run module-02-rag-vector-databases/04-vector-databases-compared/compare_stores.py
Add Pinecone (free tier, own key):
    PINECONE_API_KEY=... uv run module-02-rag-vector-databases/04-vector-databases-compared/compare_stores.py

Stores that are not available are skipped with the reason; the script still exits 0.
The corpus and the questions are embedded once, so the stores receive identical vectors.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from rag.data import load_corpus, load_questions
from rag.embeddings import EMBED_MODEL, embed
from rag.evaluation import compare_stores, print_store_table

K = int(os.getenv("K", "5"))


def main() -> int:
    chunks = load_corpus()
    questions = load_questions()
    try:
        chunk_vectors = embed([c.text for c in chunks])
        question_vectors = embed([q.question for q in questions])
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Embedding with {EMBED_MODEL} failed: {error}", file=sys.stderr)
        return 1
    print(f"{len(chunks)} chunks and {len(questions)} questions embedded with {EMBED_MODEL}\n")

    results, notes = compare_stores(chunks, chunk_vectors, questions, question_vectors, K)
    print_store_table(results, notes, K)
    print("\nSame vectors in, same neighbours out: recall should match across stores (approximate")
    print("indexes can differ slightly). What differs is setup, latency, cost, and operations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
