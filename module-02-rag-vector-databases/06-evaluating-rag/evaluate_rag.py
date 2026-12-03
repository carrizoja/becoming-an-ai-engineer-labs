"""Evaluating RAG: recall@k per store, then faithfulness of the answers with an LLM judge.

Start the Docker services first (pgvector and Weaviate; skipped with a note if they are down):
    docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
Run (Ollama, free):
    uv run module-02-rag-vector-databases/06-evaluating-rag/evaluate_rag.py
A stronger judge (recommended when you have a key):
    JUDGE_MODEL=openai/gpt-4.1-mini uv run module-02-rag-vector-databases/06-evaluating-rag/evaluate_rag.py

Answers are generated with MODEL over Chroma's top 4 chunks; the judge sees only the chunks
each answer cites. A small local judge is noisy: spot-check its verdicts before trusting the rate.
"""

import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from litellm import completion
from pydantic import BaseModel, ValidationError

from rag.adapters.chroma_store import ChromaStore
from rag.data import Chunk, load_corpus, load_questions
from rag.embeddings import EMBED_MODEL, embed
from rag.evaluation import compare_stores, print_store_table
from rag.pipeline import MODEL, NOT_IN_SOURCES, cited_numbers, generate, model_extra

K_RETRIEVAL = int(os.getenv("K", "5"))
K_ANSWER = 4
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "ollama_chat/llama3.2")
# Small models sometimes loop inside a JSON schema (repeating claims forever). A token cap and a
# timeout turn that into a "judge error" verdict instead of a run that never ends.
JUDGE_MAX_TOKENS = 600
JUDGE_TIMEOUT_S = 120

JUDGE_PROMPT = """You check whether an answer is faithful to its sources.

Sources:

{sources}

Answer: {answer}

List every claim in the answer. For each claim, decide whether the sources state it or
directly imply it. A claim that contradicts the sources, or that the sources do not mention,
is unsupported. Set `faithful` to true only when every claim is supported."""


class Claim(BaseModel):
    claim: str
    supported: bool


class Verdict(BaseModel):
    claims: list[Claim]
    faithful: bool


def judge(answer: str, cited: list[Chunk]) -> Verdict:
    sources = "\n\n".join(f"- {c.text}" for c in cited)
    response = completion(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(sources=sources, answer=answer)}],
        response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": Verdict.model_json_schema()}},
        temperature=0,
        max_tokens=JUDGE_MAX_TOKENS,
        timeout=JUDGE_TIMEOUT_S,
        **model_extra(JUDGE_MODEL),
    )
    verdict = Verdict.model_validate_json(response.choices[0].message.content or "")
    # Trust the per-claim checks over the summary flag when they disagree.
    return verdict.model_copy(update={"faithful": verdict.faithful and all(c.supported for c in verdict.claims)})


def assess(question, answer: str, hits: list[Chunk]) -> tuple[str, str]:
    """Return (verdict, detail) for one answer."""
    if NOT_IN_SOURCES in answer:
        return ("correct refusal", "") if not question.answerable else ("refused", "answerable, but the model refused")
    cited = cited_numbers(answer)
    if not cited:
        return "uncited", "no [n] markers to check"
    missing = [n for n in cited if not 1 <= n <= len(hits)]
    if missing:
        return "bad citation", f"cites {missing}, only [1]..[{len(hits)}] exist"
    try:
        verdict = judge(answer, [hits[n - 1] for n in cited])
    except ValidationError:
        return "judge error", "the judge's output did not match the schema (or was cut off)"
    except Exception as error:  # A failed judge call is one verdict, not the end of the run.
        return "judge error", f"{type(error).__name__}: {str(error).splitlines()[0][:120]}"
    unsupported = [c.claim for c in verdict.claims if not c.supported]
    if verdict.faithful:
        return "faithful", ""
    return "unfaithful", "; ".join(unsupported)[:160] or "judge marked it unfaithful"


def main() -> int:
    chunks = load_corpus()
    questions = load_questions()
    try:
        chunk_vectors = embed([c.text for c in chunks])
        question_vectors = embed([q.question for q in questions])
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Embedding with {EMBED_MODEL} failed: {error}", file=sys.stderr)
        return 1

    print(f"Part 1. Retrieval: recall@{K_RETRIEVAL} per store over {len(questions)} questions\n")
    results, notes = compare_stores(chunks, chunk_vectors, questions, question_vectors, K_RETRIEVAL)
    print_store_table(results, notes, K_RETRIEVAL)
    sys.stdout.flush()

    print(f"\nPart 2. Faithfulness: answers by {MODEL} (top {K_ANSWER} from Chroma), judged by {JUDGE_MODEL}\n")
    store = ChromaStore(collection="evaluation")
    store.upsert(chunks, chunk_vectors)
    counts: Counter[str] = Counter()
    try:
        for number, (question, vector) in enumerate(zip(questions, question_vectors), start=1):
            hits = [chunk for chunk, _ in store.query(vector, K_ANSWER)]
            answer = generate(question.question, hits)
            verdict, detail = assess(question, answer, hits)
            counts[verdict] += 1
            print(f"{number:>2}. {verdict:<15} {question.question}", flush=True)
            print(f"    answer: {' '.join(answer.split())[:200]}")
            if detail:
                print(f"    why:    {detail}", flush=True)
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed: {error}", file=sys.stderr)
        return 1

    judged = counts["faithful"] + counts["unfaithful"]
    print("\nSummary: " + ", ".join(f"{name} {count}" for name, count in counts.most_common()))
    if judged:
        print(f"Faithfulness: {counts['faithful']}/{judged} judged answers = {counts['faithful'] / judged:.0%}")
    print("Spot-check two 'faithful' and two 'unfaithful' verdicts by reading the cited chunks yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
