"""Module 7 spike (task 1.1): is there a gap worth fine-tuning, and what does closing it cost?

Phases, each run on its own and recorded in `spike-results.json` next to this file:
    gap        Module 2's pipeline answers the 19 questions with each model in MODELS (through
               Ollama) and Module 2's judge scores them: the gap a small model has to close.
    datagen    the teacher (llama3.1:8b) writes question-and-answer pairs for a few chunks;
               records the time per pair, to estimate the full training set.
    paraphrase similarity of paraphrased evaluation questions to the originals, to pick the
               contamination threshold.
    lora       (spike_lora.py, needs the fine-tuning group) a few LoRA steps on the datagen pairs.

Run from the repository root (needs Ollama):
    uv run module-07-fine-tuning/spike.py gap
    MODELS=qwen2.5:0.5b MAX_QUESTIONS=3 uv run module-07-fine-tuning/spike.py gap
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODULE_2 = HERE.parent / "module-02-rag-vector-databases"
sys.path.insert(0, str(MODULE_2))

from rag.adapters.chroma_store import ChromaStore  # noqa: E402
from rag.data import load_corpus, load_questions  # noqa: E402
from rag.embeddings import embed  # noqa: E402
from rag.pipeline import generate  # noqa: E402

RESULTS = HERE / "spike-results.json"
MODELS = [m.strip() for m in os.getenv("MODELS", "qwen2.5:0.5b,qwen2.5:1.5b,llama3.1:8b").split(",") if m.strip()]
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0")) or None
K_ANSWER = 4  # Module 2's evaluation answers from the top 4 chunks.


def load_evaluation():
    """Module 2's `assess` (refusal, citation, and faithfulness with its judge), loaded by path."""
    path = MODULE_2 / "06-evaluating-rag" / "evaluate_rag.py"
    spec = importlib.util.spec_from_file_location("module2_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(phase: str, data: Any) -> None:
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[phase] = data
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


def gap() -> int:
    evaluation = load_evaluation()
    chunks = load_corpus()
    questions = load_questions()[:MAX_QUESTIONS]
    store = ChromaStore(collection="module7-spike")
    store.upsert(chunks, embed([c.text for c in chunks]))
    question_vectors = embed([q.question for q in questions])
    hits_per_question = [[chunk for chunk, _ in store.query(v, K_ANSWER)] for v in question_vectors]

    report: dict[str, Any] = {"judge": evaluation.JUDGE_MODEL, "questions": len(questions), "models": {}}
    for model in MODELS:
        counts: Counter[str] = Counter()
        rows = []
        started = time.perf_counter()
        for question, hits in zip(questions, hits_per_question):
            t0 = time.perf_counter()
            answer = generate(question.question, hits, model=f"ollama_chat/{model}")
            seconds = time.perf_counter() - t0
            verdict, detail = evaluation.assess(question, answer, hits)
            counts[verdict] += 1
            rows.append({"question": question.question, "verdict": verdict, "detail": detail,
                         "answer": answer, "seconds": round(seconds, 2)})
        total = time.perf_counter() - started
        answer_seconds = sum(r["seconds"] for r in rows)
        judged = counts["faithful"] + counts["unfaithful"]
        summary = {
            "verdicts": dict(counts),
            "faithful_of_judged": f"{counts['faithful']}/{judged}",
            "seconds_per_answer": round(answer_seconds / len(rows), 2),
            "total_seconds_with_judge": round(total, 1),
            "rows": rows,
        }
        report["models"][model] = summary
        print(f"{model:<14} {dict(counts)}  faithful {summary['faithful_of_judged']}  "
              f"{summary['seconds_per_answer']} s/answer", flush=True)
    save("gap", report)
    return 0


TEACHER = os.getenv("TEACHER", "llama3.1:8b")
DATAGEN_CHUNKS = int(os.getenv("DATAGEN_CHUNKS", "3"))
QUESTION_PROMPT = """Here is a passage from a course on AI engineering:

{text}

Write {n} different questions a student could ask that this passage answers. Each question
must make sense on its own, without the passage. Reply with JSON: {{"questions": ["...", ...]}}"""


def teacher_json(prompt: str) -> dict:
    from litellm import completion

    from rag.pipeline import model_extra

    response = completion(model=f"ollama_chat/{TEACHER}", messages=[{"role": "user", "content": prompt}],
                          response_format={"type": "json_object"}, temperature=0.7,
                          **model_extra(f"ollama_chat/{TEACHER}"))
    return json.loads(response.choices[0].message.content or "{}")


def datagen() -> int:
    """A few chunks' worth of pairs, built the way inference sees them: retrieve, then answer."""
    from rag.pipeline import build_messages, cited_numbers, is_refusal

    chunks = load_corpus()
    store = ChromaStore(collection="module7-spike")
    store.upsert(chunks, embed([c.text for c in chunks]))
    pairs = []
    started = time.perf_counter()
    for chunk in chunks[:: max(1, len(chunks) // DATAGEN_CHUNKS)][:DATAGEN_CHUNKS]:
        t0 = time.perf_counter()
        questions = teacher_json(QUESTION_PROMPT.format(text=chunk.text, n=3)).get("questions", [])
        question_seconds = time.perf_counter() - t0
        for question in questions:
            hits = [c for c, _ in store.query(embed([question])[0], K_ANSWER)]
            t1 = time.perf_counter()
            answer = generate(question, hits, model=f"ollama_chat/{TEACHER}")
            pairs.append({
                "chunk": chunk.id, "question": question, "answer": answer,
                "source_retrieved": chunk.id in [h.id for h in hits],
                "cites": bool(cited_numbers(answer)), "refusal": is_refusal(answer),
                "answer_seconds": round(time.perf_counter() - t1, 2),
                "messages": build_messages(question, hits) + [{"role": "assistant", "content": answer}],
            })
        print(f"{chunk.id}: {len(questions)} questions in {question_seconds:.1f} s", flush=True)
    total = time.perf_counter() - started
    report = {
        "teacher": TEACHER, "chunks": DATAGEN_CHUNKS, "pairs": len(pairs),
        "seconds_per_pair": round(total / max(1, len(pairs)), 2),
        "estimated_minutes_for_79_chunks_x3": round(total / max(1, len(pairs)) * 79 * 3 / 60, 1),
        "source_retrieved": sum(p["source_retrieved"] for p in pairs),
        "cited": sum(p["cites"] for p in pairs), "refusals": sum(p["refusal"] for p in pairs),
        "pairs_detail": pairs,
    }
    print({k: v for k, v in report.items() if k != "pairs_detail"})
    save("datagen", report)
    return 0


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5))


def paraphrase() -> int:
    """How close a paraphrase of an evaluation question sits, against unrelated questions."""
    questions = [q.question for q in load_questions()]
    paraphrases = []
    for question in questions:
        reply = teacher_json(f'Rewrite this question in different words, same meaning. Reply with JSON: {{"question": "..."}}\n\n{question}')
        paraphrases.append(reply.get("question", ""))
    original_vectors = embed(questions)
    paraphrase_vectors = embed(paraphrases)
    to_original = [cosine(p, o) for p, o in zip(paraphrase_vectors, original_vectors)]
    nearest_other = [max(cosine(o, other) for j, other in enumerate(original_vectors) if j != i)
                     for i, o in enumerate(original_vectors)]
    report = {
        "paraphrase_to_original": {"min": round(min(to_original), 4), "median": round(sorted(to_original)[len(to_original) // 2], 4), "max": round(max(to_original), 4)},
        "nearest_other_evaluation_question": {"min": round(min(nearest_other), 4), "median": round(sorted(nearest_other)[len(nearest_other) // 2], 4), "max": round(max(nearest_other), 4)},
        "pairs": [{"question": q, "paraphrase": p, "similarity": round(s, 4)} for q, p, s in zip(questions, paraphrases, to_original)],
    }
    print({k: v for k, v in report.items() if k != "pairs"})
    save("paraphrase", report)
    return 0


def format_checks(answer: str) -> dict[str, bool]:
    """Judge-free checks of the format Module 2's instructions ask for."""
    import re

    from rag.pipeline import NOT_IN_SOURCES, cited_numbers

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


def rejudge() -> int:
    """Score the recorded `gap` answers again with JUDGE_MODEL (set it in the environment)."""
    evaluation = load_evaluation()
    results = json.loads(RESULTS.read_text())
    chunks = load_corpus()
    questions = load_questions()
    store = ChromaStore(collection="module7-spike")
    store.upsert(chunks, embed([c.text for c in chunks]))
    hits_per_question = [[c for c, _ in store.query(v, K_ANSWER)] for v in embed([q.question for q in questions])]
    report: dict[str, Any] = {"judge": evaluation.JUDGE_MODEL, "models": {}}
    for model, summary in results["gap"]["models"].items():
        counts: Counter[str] = Counter()
        formats: Counter[str] = Counter()
        rows = []
        for question, hits, row in zip(questions, hits_per_question, summary["rows"]):
            verdict, detail = evaluation.assess(question, row["answer"], hits)
            checks = format_checks(row["answer"])
            counts[verdict] += 1
            formats.update(name for name, ok in checks.items() if ok)
            rows.append({"question": row["question"], "verdict": verdict, "detail": detail, **checks})
        judged = counts["faithful"] + counts["unfaithful"]
        report["models"][model] = {"verdicts": dict(counts), "faithful_of_judged": f"{counts['faithful']}/{judged}",
                                   "format": dict(formats), "rows": rows}
        print(f"{model:<14} {dict(counts)}  faithful {counts['faithful']}/{judged}  format {dict(formats)}", flush=True)
    save(f"rejudge:{evaluation.JUDGE_MODEL}", report)
    return 0


PHASES = {"gap": gap, "datagen": datagen, "paraphrase": paraphrase, "rejudge": rejudge}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PHASES:
        print(f"usage: spike.py {{{','.join(PHASES)}}}", file=sys.stderr)
        sys.exit(2)
    sys.exit(PHASES[sys.argv[1]]())
