"""Retrieval metrics against the labelled question set."""

import time
from dataclasses import dataclass

from rag.data import Question


def recall_at_k(retrieved_ids: list[str], expected_ids: tuple[str, ...], k: int) -> float:
    """Share of the expected chunks that appear in the top k."""
    top = set(retrieved_ids[:k])
    return sum(1 for e in expected_ids if e in top) / len(expected_ids)


def hit_at_k(retrieved_ids: list[str], expected_ids: tuple[str, ...], k: int) -> bool:
    """True when at least one expected chunk appears in the top k."""
    return bool(set(retrieved_ids[:k]) & set(expected_ids))


@dataclass
class RetrievalScore:
    recall: float  # mean recall@k over answerable questions
    hits: int  # answerable questions with at least one expected chunk in the top k
    total: int  # answerable questions


def score_retrieval(results: list[tuple[Question, list[str]]], k: int) -> RetrievalScore:
    """`results` pairs each question with its retrieved chunk ids, best first."""
    answerable = [(q, ids) for q, ids in results if q.answerable]
    recall = sum(recall_at_k(ids, q.expected_chunk_ids, k) for q, ids in answerable) / len(answerable)
    hits = sum(hit_at_k(ids, q.expected_chunk_ids, k) for q, ids in answerable)
    return RetrievalScore(recall, hits, len(answerable))


@dataclass
class StoreResult:
    name: str
    score: RetrievalScore
    index_seconds: float
    median_query_ms: float


def compare_stores(chunks, chunk_vectors, questions, question_vectors, k: int) -> tuple[list[StoreResult], list[str]]:
    """Index the same vectors in every available store and score each one on the same questions.

    Returns the per-store results and one note per store that was skipped or failed.
    """
    from rag.adapters import open_stores

    results, notes = [], []
    for name, store, reason in open_stores():
        if store is None:
            notes.append(f"{name}: {reason}")
            continue
        try:
            started = time.perf_counter()
            store.upsert(chunks, chunk_vectors)
            index_seconds = time.perf_counter() - started
            retrieved, latencies = [], []
            for question, vector in zip(questions, question_vectors):
                started = time.perf_counter()
                hits = store.query(vector, k)
                latencies.append((time.perf_counter() - started) * 1000)
                retrieved.append((question, [chunk.id for chunk, _ in hits]))
            median = sorted(latencies)[len(latencies) // 2]
            results.append(StoreResult(name, score_retrieval(retrieved, k), index_seconds, median))
        except Exception as error:
            notes.append(f"{name}: failed: {error}")
        finally:
            store.close()
    return results, notes


def print_store_table(results: list[StoreResult], notes: list[str], k: int) -> None:
    print(f"{'store':<10} {'recall@' + str(k):>9} {'hit@' + str(k):>8} {'index s':>8} {'query ms (median)':>18}")
    for r in results:
        print(
            f"{r.name:<10} {r.score.recall:>9.2f} {r.score.hits:>4}/{r.score.total:<3} "
            f"{r.index_seconds:>8.2f} {r.median_query_ms:>18.1f}"
        )
    for note in notes:
        print(note)
