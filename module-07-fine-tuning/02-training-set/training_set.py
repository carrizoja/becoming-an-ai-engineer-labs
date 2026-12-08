"""Build the training set for the fine-tune: llama3.1:8b writes the pairs, and a contamination check
keeps the 19 evaluation questions out of them.

Steps, each printing its counts:
1. Use the chunks that source no evaluation question.
2. The teacher writes questions for each chunk; each is answered the way the evaluation answers
   (the top 4 chunks from retrieval, Module 2's prompt, temperature 0). Answers that do not follow the
   format (cited, one to three sentences, not starting with a citation, no refusal) are dropped.
3. Unanswerable pairs: the teacher writes questions a chunk does not answer. A pair is kept only when the
   teacher, given the retrieved chunks, also replies NOT_IN_SOURCES; that reply is the target.
4. The base model's chat template turns each pair into training text.
5. Pairs with the same question are deduplicated.
6. Pairs are split 90/10 by chunk, so no chunk is in both sets.
7. The contamination check drops every question whose embedding is 0.75 or more similar to an
   evaluation question, and lists the ones between 0.65 and 0.75 for you to read.

Writes train.jsonl, validation.jsonl, and generation-settings.json next to this file. The set is
committed, so the later exercises do not regenerate it. The teacher samples at temperature 0.7, so a new
run gives a different set.

Run from the repository root (needs Ollama with llama3.1:8b and nomic-embed-text, and the
`fine-tuning` group for the base model's tokenizer; about 15 minutes on a laptop GPU):
    uv run --group fine-tuning module-07-fine-tuning/02-training-set/training_set.py
    MAX_CHUNKS=3 OUTPUT_DIR=/tmp/set uv run --group fine-tuning module-07-fine-tuning/02-training-set/training_set.py

A MAX_CHUNKS run writes nothing unless OUTPUT_DIR is set, so it cannot replace the committed set.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import bootstrap  # noqa: E402,F401
import evaluation  # noqa: E402
import models  # noqa: E402
from rag.data import Chunk, Question, load_corpus, load_questions  # noqa: E402
from rag.embeddings import EMBED_MODEL  # noqa: E402
from rag.pipeline import NOT_IN_SOURCES, OLLAMA_URL, build_messages, cited_numbers, generate, model_extra  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"]) if os.getenv("OUTPUT_DIR") else None
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "0")) or None

ANSWERABLE_PER_CHUNK = 3
UNANSWERABLE_PER_CHUNK = 1
TEACHER_TEMPERATURE = 0.7
VALIDATION_FRACTION = 0.1
SPLIT_SEED = 7
CONTAMINATION_THRESHOLD = 0.75
REVIEW_BAND_LOW = 0.65

ANSWERABLE_PROMPT = """Here is a passage from a course on AI engineering:

{text}

Write {n} different questions a student could ask that this passage answers. Each question
must make sense on its own, without the passage. Reply with JSON: {{"questions": ["...", ...]}}"""

UNANSWERABLE_PROMPT = """Here is a passage from a course on AI engineering:

{text}

Write {n} questions a student could ask on the same topic that this passage does NOT answer: they
ask for a detail, a number, or a fact the passage never states. Each question must make sense on its
own, without the passage. Reply with JSON: {{"questions": ["...", ...]}}"""

Pair = dict[str, Any]
EmbedFn = Callable[[list[str]], list[list[float]]]


def usable_chunks(chunks: list[Chunk], questions: list[Question]) -> tuple[list[Chunk], list[Chunk]]:
    """Split the chunks into those free to generate from and those that source an evaluation question."""
    sources = {chunk_id for q in questions for chunk_id in q.expected_chunk_ids}
    return [c for c in chunks if c.id not in sources], [c for c in chunks if c.id in sources]


def answer_problem(answer: str, sources: int) -> str | None:
    """Why an answer is not a good target for a grounded question, or None if it is."""
    checks = evaluation.format_checks(answer)
    if checks["refusal_only"] or checks["mixed_refusal"]:
        return "refused"
    if not checks["cites"]:
        return "no citation"
    if any(n < 1 or n > sources for n in cited_numbers(answer)):
        return "cites a missing source"
    if checks["starts_with_citation"]:
        return "starts with a citation"
    if not checks["at_most_3_sentences"]:
        return "over three sentences"
    return None


def teacher_questions(text: str, prompt: str, n: int) -> list[str]:
    from litellm import completion

    model = f"ollama_chat/{models.TEACHER}"
    response = completion(model=model, messages=[{"role": "user", "content": prompt.format(text=text, n=n)}],
                          response_format={"type": "json_object"}, temperature=TEACHER_TEMPERATURE,
                          **model_extra(model))
    try:
        questions = json.loads(response.choices[0].message.content or "{}").get("questions", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    return [q.strip() for q in questions if isinstance(q, str) and q.strip()][:n]


def normalize(question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split())


def deduplicate(pairs: list[Pair]) -> list[Pair]:
    """Keep the first pair for each question, ignoring case, punctuation, and spacing."""
    seen: set[str] = set()
    unique = []
    for pair in pairs:
        key = normalize(pair["question"])
        if key not in seen:
            seen.add(key)
            unique.append(pair)
    return unique


def split_by_chunk(pairs: list[Pair], validation_fraction: float = VALIDATION_FRACTION,
                   seed: int = SPLIT_SEED) -> tuple[list[Pair], list[Pair]]:
    """Hold out a share of the chunks, not of the pairs, so no chunk is in both sets."""
    chunk_ids = sorted({p["chunk"] for p in pairs})
    random.Random(seed).shuffle(chunk_ids)
    held_out = set(chunk_ids[:max(1, round(len(chunk_ids) * validation_fraction))]) if len(chunk_ids) > 1 else set()
    return [p for p in pairs if p["chunk"] not in held_out], [p for p in pairs if p["chunk"] in held_out]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def contamination_check(pairs: list[Pair], evaluation_questions: list[Question], embed_fn: EmbedFn,
                        threshold: float = CONTAMINATION_THRESHOLD, band_low: float = REVIEW_BAND_LOW,
                        ) -> tuple[list[Pair], list[Pair], list[dict[str, Any]]]:
    """Drop pairs whose question is at least `threshold` similar to an evaluation question. Also return
    the kept ones between `band_low` and `threshold`, closest first, for a person to read."""
    if not pairs:
        return [], [], []
    texts = [q.question for q in evaluation_questions]
    vectors = embed_fn([p["question"] for p in pairs] + texts)
    evaluation_vectors = vectors[len(pairs):]
    kept, dropped, review = [], [], []
    for pair, vector in zip(pairs, vectors[:len(pairs)], strict=True):
        similarity, closest = max((cosine(vector, v), t) for v, t in zip(evaluation_vectors, texts, strict=True))
        if similarity >= threshold:
            dropped.append(pair)
            continue
        kept.append(pair)
        if similarity >= band_low:
            review.append({"question": pair["question"], "evaluation_question": closest,
                           "similarity": round(similarity, 3), "chunk": pair["chunk"]})
    return kept, dropped, sorted(review, key=lambda r: -r["similarity"])


def apply_chat_template(pairs: list[Pair], tokenizer: Any) -> list[Pair]:
    """Add `messages` (the prompt and the answer) and `text` (the base model's chat template over them)."""
    rows = []
    for pair in pairs:
        messages = [{"role": "user", "content": pair["prompt"]}, {"role": "assistant", "content": pair["answer"]}]
        row = {k: v for k, v in pair.items() if k != "prompt"}
        rows.append({**row, "messages": messages, "text": tokenizer.apply_chat_template(messages, tokenize=False)})
    return rows


def generate_questions(chunks: list[Chunk], prompt: str, n: int) -> list[Pair]:
    pairs = []
    for number, chunk in enumerate(chunks, start=1):
        questions = teacher_questions(chunk.text, prompt, n)
        pairs.extend({"chunk": chunk.id, "question": q} for q in questions)
        print(f"  {number:>2}/{len(chunks)} {chunk.id}: {len(questions)} questions", flush=True)
    return pairs


def answer_pairs(candidates: list[Pair], kind: str) -> tuple[list[Pair], Counter]:
    """Retrieve and answer each question the way the evaluation does; keep the usable pairs."""
    hits = evaluation.retrieve([Question(p["question"], ()) for p in candidates]) if candidates else []
    kept: list[Pair] = []
    dropped: Counter = Counter()
    for number, (candidate, chunks) in enumerate(zip(candidates, hits, strict=True), start=1):
        answer = generate(candidate["question"], chunks, model=f"ollama_chat/{models.TEACHER}")
        if kind == "answerable":
            problem = answer_problem(answer, len(chunks))
        else:
            problem = None if " ".join(answer.split()) == NOT_IN_SOURCES else "answered"
        if problem:
            dropped[problem] += 1
        else:
            kept.append({**candidate, "kind": kind, "answer": answer, "sources": [c.id for c in chunks],
                         "source_retrieved": candidate["chunk"] in [c.id for c in chunks],
                         "prompt": build_messages(candidate["question"], chunks)[0]["content"]})
        if number % 20 == 0 or number == len(candidates):
            print(f"  {number:>3}/{len(candidates)} answered, {len(kept)} kept", flush=True)
    return kept, dropped


def write_jsonl(path: Path, rows: list[Pair]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def needed_models() -> list[str]:
    embed_model = EMBED_MODEL.split("/", 1)[1] if EMBED_MODEL.startswith("ollama") else None
    return list(dict.fromkeys([models.TEACHER, *([embed_model] if embed_model else [])]))


def main() -> int:
    missing = models.missing_ollama_models(needed_models(), OLLAMA_URL)
    if missing is None:
        print(f"Ollama is not running at {OLLAMA_URL}. Start it with `ollama serve` and run this again.")
        return 1
    if missing:
        print("Pull the missing models first:\n" + "\n".join(f"    ollama pull {m}" for m in missing))
        return 1
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("The chat template comes from the base model's tokenizer. Install the fine-tuning group: "
              "run with `uv run --group fine-tuning ...`.")
        return 1
    from rag.embeddings import embed

    tokenizer = AutoTokenizer.from_pretrained(models.BASE_MODEL)
    corpus = load_corpus()
    evaluation_questions = load_questions()
    counts: dict[str, Any] = {}

    usable, excluded = usable_chunks(corpus, evaluation_questions)
    chunks = usable[:MAX_CHUNKS]
    counts["chunks"] = {"corpus": len(corpus), "evaluation_sources_excluded": len(excluded), "used": len(chunks)}
    print(f"1. Chunks: {len(corpus)} in the corpus, {len(excluded)} excluded as evaluation sources, "
          f"{len(chunks)} used")

    print(f"\n2. {models.TEACHER} writes {ANSWERABLE_PER_CHUNK} questions per chunk and answers them:")
    candidates = generate_questions(chunks, ANSWERABLE_PROMPT, ANSWERABLE_PER_CHUNK)
    answerable, dropped = answer_pairs(candidates, "answerable")
    counts["answerable"] = {"questions": len(candidates), "kept": len(answerable), "dropped": dict(dropped)}
    print(f"   {len(candidates)} questions, {len(answerable)} kept; dropped: {dict(dropped) or 'none'}")

    print(f"\n3. Unanswerable: {UNANSWERABLE_PER_CHUNK} question per chunk the chunk does not answer:")
    candidates = generate_questions(chunks, UNANSWERABLE_PROMPT, UNANSWERABLE_PER_CHUNK)
    unanswerable, dropped = answer_pairs(candidates, "unanswerable")
    counts["unanswerable"] = {"questions": len(candidates), "kept": len(unanswerable), "dropped": dict(dropped)}
    print(f"   {len(candidates)} questions, {len(unanswerable)} kept (teacher also refused); "
          f"dropped: {dict(dropped) or 'none'}")

    rows = apply_chat_template(answerable + unanswerable, tokenizer)
    counts["templated"] = len(rows)
    print(f"\n4. Chat template ({models.BASE_MODEL}): {len(rows)} pairs")

    unique = deduplicate(rows)
    counts["deduplicated"] = {"before": len(rows), "after": len(unique)}
    print(f"\n5. Deduplicated: {len(rows)} -> {len(unique)} pairs")

    train, validation = split_by_chunk(unique)
    counts["split"] = {"train": len(train), "validation": len(validation),
                       "train_chunks": len({p["chunk"] for p in train}),
                       "validation_chunks": len({p["chunk"] for p in validation})}
    print(f"\n6. Split by chunk: {len(train)} training pairs from {counts['split']['train_chunks']} chunks, "
          f"{len(validation)} validation pairs from {counts['split']['validation_chunks']} chunks")

    train, train_dropped, train_review = contamination_check(train, evaluation_questions, embed)
    validation, validation_dropped, validation_review = contamination_check(validation, evaluation_questions, embed)
    review = sorted(train_review + validation_review, key=lambda r: -r["similarity"])
    counts["contamination"] = {"dropped_from_train": len(train_dropped),
                               "dropped_from_validation": len(validation_dropped),
                               "train_final": len(train), "validation_final": len(validation),
                               "for_review": len(review)}
    print(f"\n7. Contamination check (cosine >= {CONTAMINATION_THRESHOLD} to an evaluation question): "
          f"dropped {len(train_dropped)} training and {len(validation_dropped)} validation pairs; "
          f"final {len(train)} training, {len(validation)} validation")
    for pair in train_dropped + validation_dropped:
        print(f"   dropped: {pair['question']}")
    print(f"   Closest kept questions between {REVIEW_BAND_LOW} and {CONTAMINATION_THRESHOLD} "
          f"({len(review)}); read these:")
    for item in review:
        print(f"   {item['similarity']:.3f}  {item['question']}\n          ~ {item['evaluation_question']}")

    settings = {
        "date": date.today().isoformat(), "teacher": models.TEACHER, "teacher_temperature": TEACHER_TEMPERATURE,
        "answer_temperature": 0, "base_model_template": models.BASE_MODEL, "embedding_model": EMBED_MODEL,
        "retrieval_top_k": evaluation.K_ANSWER, "answerable_per_chunk": ANSWERABLE_PER_CHUNK,
        "unanswerable_per_chunk": UNANSWERABLE_PER_CHUNK, "validation_fraction": VALIDATION_FRACTION,
        "split_seed": SPLIT_SEED, "contamination_threshold": CONTAMINATION_THRESHOLD,
        "review_band": [REVIEW_BAND_LOW, CONTAMINATION_THRESHOLD], "max_chunks": MAX_CHUNKS,
        "prompts": {"answerable": ANSWERABLE_PROMPT, "unanswerable": UNANSWERABLE_PROMPT},
        "counts": counts, "review": review,
    }
    target = OUTPUT_DIR if OUTPUT_DIR else (None if MAX_CHUNKS else HERE)
    if target is None:
        print("\nMAX_CHUNKS is set and OUTPUT_DIR is not: nothing written.")
        return 0
    target.mkdir(parents=True, exist_ok=True)
    write_jsonl(target / "train.jsonl", train)
    write_jsonl(target / "validation.jsonl", validation)
    (target / "generation-settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote train.jsonl, validation.jsonl, and generation-settings.json to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
