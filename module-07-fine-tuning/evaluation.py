"""Score a model's answers to the 19 questions the way Module 2 does, plus the format checks Module 7
trains for. Exercises 01 and 04 use it, so every model is measured the same way.

Each question gets the same retrieved chunks (Module 2's top 4 from Chroma) whatever model answers,
so only the answering model changes between runs.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import bootstrap  # noqa: F401  (puts Module 2 on the path)
from rag.data import Chunk, Question, load_corpus
from rag.pipeline import NOT_IN_SOURCES, cited_numbers

K_ANSWER = 4  # Module 2's evaluation answers from the top 4 chunks.

AnswerFn = Callable[[str, list[Chunk]], str]
AssessFn = Callable[[Question, str, list[Chunk]], tuple[str, str]]


def retrieve(questions: list[Question]) -> list[list[Chunk]]:
    """Index the 79 chunks in an in-memory Chroma collection and return each question's top chunks."""
    from rag.adapters.chroma_store import ChromaStore
    from rag.embeddings import embed

    chunks = load_corpus()
    store = ChromaStore(collection="module7")
    store.upsert(chunks, embed([c.text for c in chunks]))
    return [[chunk for chunk, _ in store.query(vector, K_ANSWER)]
            for vector in embed([q.question for q in questions])]


def format_checks(answer: str) -> dict[str, bool]:
    """Judge-free checks of the format Module 2's instructions ask for: one to three sentences, each
    ending with a citation, or only NOT_IN_SOURCES."""
    text = " ".join(answer.split())
    refusal_only = text == NOT_IN_SOURCES
    sentences = [s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z\[])", text) if s.strip()]
    return {
        "refusal_only": refusal_only,
        "mixed_refusal": NOT_IN_SOURCES in text and not refusal_only,
        "cites": bool(cited_numbers(text)),
        "starts_with_citation": text.startswith("["),
        "at_most_3_sentences": len(sentences) <= 3,
    }


def evaluate(answer_fn: AnswerFn, questions: list[Question], hits: list[list[Chunk]],
             assess: AssessFn, progress: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Answer every question, time the answer, and score it with Module 2's `assess`."""
    rows = []
    for number, (question, chunks) in enumerate(zip(questions, hits, strict=True), start=1):
        started = time.perf_counter()
        answer = answer_fn(question.question, chunks)
        seconds = time.perf_counter() - started
        verdict, detail = assess(question, answer, chunks)
        rows.append({"question": question.question, "answerable": question.answerable, "answer": answer,
                     "seconds": round(seconds, 2), "verdict": verdict, "detail": detail,
                     **format_checks(answer)})
        if progress:
            progress(f"  {number:>2}/{len(questions)} {verdict:<16} {seconds:5.2f} s  {question.question[:60]}")
    return rows


def score_answers(answers: list[tuple[str, float]], questions: list[Question], hits: list[list[Chunk]],
                  assess: AssessFn) -> list[dict[str, Any]]:
    """Score answers recorded earlier, with the seconds each took. Exercise 04 generates every answer
    on the GPU first and judges them after, because the judge and the model do not fit together."""
    rows = []
    for (answer, seconds), question, chunks in zip(answers, questions, hits, strict=True):
        verdict, detail = assess(question, answer, chunks)
        rows.append({"question": question.question, "answerable": question.answerable, "answer": answer,
                     "seconds": round(seconds, 2), "verdict": verdict, "detail": detail,
                     **format_checks(answer)})
    return rows


def format_rate(rows: list[dict[str, Any]]) -> float:
    """Share of answers in the format the adapter is trained for: only NOT_IN_SOURCES, or cited, not
    starting with a citation, within three sentences, and with no refusal mixed in."""
    ok = sum(1 for r in rows if r["refusal_only"] or (
        r["cites"] and not r["starts_with_citation"] and r["at_most_3_sentences"] and not r["mixed_refusal"]))
    return round(ok / len(rows), 4) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Faithfulness, citations, refusals, format, and time over one model's rows."""
    verdicts = Counter(r["verdict"] for r in rows)
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    judged = verdicts["faithful"] + verdicts["unfaithful"]
    # An answer with NOT_IN_SOURCES anywhere in it is a refusal, even when it also cites.
    cited = sum(1 for r in answerable if r["cites"] and not (r["refusal_only"] or r["mixed_refusal"]))
    return {
        "faithful": f"{verdicts['faithful']}/{judged}",
        "faithful_rate": round(verdicts["faithful"] / judged, 3) if judged else None,
        "cited_answers": f"{cited}/{len(answerable)}",
        "wrong_refusals": verdicts["refused"],
        "mixed_refusals": sum(1 for r in rows if r["mixed_refusal"]),
        "correct_refusals": f"{verdicts['correct refusal']}/{len(unanswerable)}",
        "starts_with_citation": sum(1 for r in rows if r["starts_with_citation"]),
        "within_three_sentences": f"{sum(1 for r in rows if r['at_most_3_sentences'])}/{len(rows)}",
        "format_rate": format_rate(rows),
        "seconds_per_question": round(statistics.fmean(r["seconds"] for r in rows), 2) if rows else None,
        "verdicts": dict(verdicts),
    }
