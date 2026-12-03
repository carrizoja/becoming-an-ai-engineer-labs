"""Chunking strategies: re-chunk the course at several sizes and compare retrieval.

Run (Ollama, free):  uv run module-02-rag-vector-databases/02-chunking-strategies/chunking.py
Other sizes:         SIZES=200,500,1000 uv run module-02-rag-vector-databases/02-chunking-strategies/chunking.py

The question labels point at chunk ids of the default chunking (800 characters). Other sizes
produce other chunks, so a retrieved chunk counts as a hit when it comes from the same
section (lesson + heading) as an expected chunk. Same rule for every size, including 800.
"""

import os
import re
import sys
import time
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from rag.adapters.chroma_store import ChromaStore
from rag.data import Chunk, load_corpus, load_questions
from rag.embeddings import embed

SIZES = [int(s) for s in os.getenv("SIZES", "300,800,1500").split(",")]
OVERLAP_RATIO = 0.2  # overlap as a share of the chunk size
K = int(os.getenv("K", "5"))


def rebuild_sections(chunks: list[Chunk]) -> list[tuple[Chunk, str]]:
    """Join each section's chunks back into one text, removing the overlap between neighbours."""
    sections = []
    for _, group in groupby(chunks, key=lambda c: c.section):
        parts = list(group)
        text = parts[0].text
        for part in parts[1:]:
            # The next chunk starts with the last sentences of the previous one: drop that prefix.
            overlap = next(
                (n for n in range(min(len(text), len(part.text)), 19, -1)
                 if text.endswith(part.text[:n]) and (n == len(part.text) or part.text[n] == " ")),
                0,
            )
            text = f"{text} {part.text[overlap:].lstrip()}"
        sections.append((parts[0], text))
    return sections


def split_sentences(text: str, max_chars: int) -> list[str]:
    pieces = []
    for sentence in re.split(r"(?<=[.!?:])\s+", text):
        pieces.extend(sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars))
    return [p for p in pieces if p]


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Greedy packing of sentences up to max_chars; each chunk repeats the previous one's tail."""
    chunks, current = [], []
    joined = lambda parts: " ".join(parts)  # noqa: E731
    for piece in split_sentences(text, max_chars):
        if current and len(joined([*current, piece])) > max_chars:
            chunks.append(joined(current))
            overlap = []
            for sentence in reversed(current):
                candidate = [sentence, *overlap]
                if len(joined(candidate)) > overlap_chars or len(joined([*candidate, piece])) > max_chars:
                    break
                overlap = candidate
            current = overlap
        current.append(piece)
    if current:
        chunks.append(joined(current))
    return chunks


def rechunk(sections: list[tuple[Chunk, str]], max_chars: int) -> list[Chunk]:
    out = []
    for first, text in sections:
        for n, piece in enumerate(chunk_text(text, max_chars, int(max_chars * OVERLAP_RATIO))):
            out.append(Chunk(f"{first.section}--{n}", first.lesson, first.lesson_title, first.heading, piece))
    return out


def main() -> int:
    sections = rebuild_sections(load_corpus())
    questions = [q for q in load_questions() if q.answerable]
    print(f"{len(sections)} sections, {len(questions)} answerable questions, section-level hit@{K}\n")
    print(f"{'size':>6} {'chunks':>7} {'avg chars':>10} {'hit@' + str(K):>8} {'index s':>8}")
    try:
        question_vectors = embed([q.question for q in questions])
        for size in SIZES:
            chunks = rechunk(sections, size)
            started = time.perf_counter()
            store = ChromaStore(collection=f"chunks_{size}")
            store.upsert(chunks, embed([c.text for c in chunks]))
            elapsed = time.perf_counter() - started
            hits = 0
            for question, vector in zip(questions, question_vectors):
                expected = {e.rsplit("--", 1)[0] for e in question.expected_chunk_ids}
                hits += any(c.section in expected for c, _ in store.query(vector, K))
            average = sum(len(c.text) for c in chunks) / len(chunks)
            print(f"{size:>6} {len(chunks):>7} {average:>10.0f} {hits:>4}/{len(questions):<3} {elapsed:>8.1f}")
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Embedding request failed: {error}", file=sys.stderr)
        return 1
    print("\nSmaller chunks are more precise but split ideas apart; larger ones keep context but")
    print("dilute the vector and fill the prompt faster. Read the counts, not only the hit rate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
