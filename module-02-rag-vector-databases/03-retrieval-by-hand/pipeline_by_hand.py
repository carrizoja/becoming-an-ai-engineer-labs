"""A retrieval pipeline by hand: embed the corpus, store it in Chroma, retrieve, and answer with citations.

Run (Ollama, free):      uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py
Your own question:       uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py "What is few-shot prompting?"
Keep the index on disk:  CHROMA_PATH=.chroma uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py
Hosted model, own key:   MODEL=openai/gpt-4.1-mini EMBED_MODEL=openai/text-embedding-3-small uv run ...

No Docker: Chroma runs inside this Python process.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from rag.adapters.chroma_store import ChromaStore
from rag.data import load_corpus
from rag.embeddings import EMBED_MODEL, embed, embed_one
from rag.pipeline import MODEL, NOT_IN_SOURCES, cited_numbers, generate

K = int(os.getenv("K", "4"))
DEFAULT_QUESTION = "Which temperature should I use when extracting data from text?"


def main() -> int:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    chunks = load_corpus()

    try:
        # 1. Index: one vector per chunk, stored next to the chunk and its metadata.
        started = time.perf_counter()
        vectors = embed([c.text for c in chunks])
        store = ChromaStore(path=os.getenv("CHROMA_PATH"))
        store.upsert(chunks, vectors)
        print(f"1. Indexed {len(chunks)} chunks with {EMBED_MODEL} ({len(vectors[0])} dimensions) "
              f"in {time.perf_counter() - started:.1f}s")

        # 2. Retrieve: embed the question with the same model and ask the store for the nearest chunks.
        hits = store.query(embed_one(question), K)
        print(f"\n2. Question: {question}\n   Top {K} chunks (cosine similarity):")
        for n, (chunk, score) in enumerate(hits, start=1):
            print(f"   [{n}] {score:.3f}  {chunk.lesson_title} > {chunk.heading}  ({chunk.id})")

        # 3. Generate: the numbered chunks go into the prompt; the model cites them by number.
        answer = generate(question, [chunk for chunk, _ in hits])
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed ({EMBED_MODEL} / {MODEL}): {error}", file=sys.stderr)
        return 1

    print(f"\n3. Answer from {MODEL}:\n   {answer}")
    if NOT_IN_SOURCES in answer:
        print("\n   The model found no answer in the retrieved sources.")
        return 0
    cited = cited_numbers(answer)
    print("\n   Cited sources:")
    for n in cited:
        if 1 <= n <= len(hits):
            print(f"   [{n}] {hits[n - 1][0].lesson_title} > {hits[n - 1][0].heading}")
        else:
            print(f"   [{n}] does not exist: the model cited a source it was not given")
    if not cited:
        print("   none: the answer has no [n] markers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
