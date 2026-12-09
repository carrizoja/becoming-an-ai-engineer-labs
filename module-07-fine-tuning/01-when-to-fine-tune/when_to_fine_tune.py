"""Measure the gap fine-tuning has to close: a small model against llama3.1:8b on the 19 questions.

Both models answer through Module 2's RAG pipeline: the same top 4 chunks from Chroma, the same
prompt, temperature 0. Only the answering model changes. Each answer is scored with Module 2's
`assess` (refusals, citations, and faithfulness with an LLM judge) and with judge-free format
checks: does it cite, start with a citation, stay within three sentences, mix a refusal into an
answer.

The judge is llama3.1:8b, not Module 2's llama3.2: llama3.2 read sentences of the sources as
claims of the answer and marked good answers unfaithful (see the README). The judge also answers in
the comparison; the lesson discusses what that means for the numbers.

Run from the repository root (needs Ollama with qwen2.5:1.5b, llama3.1:8b, and nomic-embed-text;
about 5 minutes on a laptop GPU):
    uv run module-07-fine-tuning/01-when-to-fine-tune/when_to_fine_tune.py
    MAX_QUESTIONS=3 uv run module-07-fine-tuning/01-when-to-fine-tune/when_to_fine_tune.py
    MODELS=qwen2.5:0.5b,llama3.1:8b uv run module-07-fine-tuning/01-when-to-fine-tune/when_to_fine_tune.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import bootstrap  # noqa: E402
import evaluation  # noqa: E402
import models  # noqa: E402
from rag.data import load_questions  # noqa: E402
from rag.embeddings import EMBED_MODEL  # noqa: E402
from rag.pipeline import OLLAMA_URL, generate  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
MODELS = [m.strip() for m in os.getenv("MODELS", f"{models.OLLAMA_BASE_MODEL},{models.JUDGE}").split(",") if m.strip()]
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0")) or None

ROWS = [
    ("Faithful (of judged answers)", "faithful"),
    ("Answerable questions answered with citations", "cited_answers"),
    ("Answerable questions refused", "wrong_refusals"),
    ("Answers with NOT_IN_SOURCES mixed in", "mixed_refusals"),
    ("Unanswerable questions refused", "correct_refusals"),
    ("Answers starting with a citation", "starts_with_citation"),
    ("Answers within three sentences", "within_three_sentences"),
    ("Seconds per answer", "seconds_per_question"),
]


def needed_models() -> list[str]:
    embed = EMBED_MODEL.split("/", 1)[1] if EMBED_MODEL.startswith("ollama") else None
    return list(dict.fromkeys([*MODELS, models.JUDGE, *([embed] if embed else [])]))


def print_table(summaries: dict[str, dict]) -> None:
    names = list(summaries)
    width = max(len(label) for label, _ in ROWS)
    print(f"\n{'':<{width}}  " + "  ".join(f"{n:>14}" for n in names))
    for label, key in ROWS:
        print(f"{label:<{width}}  " + "  ".join(f"{str(summaries[n][key]):>14}" for n in names))


def main() -> int:
    missing = models.missing_ollama_models(needed_models(), OLLAMA_URL)
    if missing is None:
        print(f"Ollama is not running at {OLLAMA_URL}. Start it with `ollama serve` and run this again.")
        return 1
    if missing:
        print("Pull the missing models first:\n" + "\n".join(f"    ollama pull {m}" for m in missing))
        return 1

    module2 = bootstrap.load_module2_evaluation()
    module2.JUDGE_MODEL = f"ollama_chat/{models.JUDGE}"
    questions = load_questions()[:MAX_QUESTIONS]
    print(f"Retrieving the top {evaluation.K_ANSWER} chunks for {len(questions)} questions ...")
    hits = evaluation.retrieve(questions)

    report: dict = {"date": date.today().isoformat(), "judge": models.JUDGE, "questions": len(questions),
                    "k": evaluation.K_ANSWER, "models": {}}
    for model in MODELS:
        print(f"\n{model} answers; {models.JUDGE} judges:")
        rows = evaluation.evaluate(
            lambda question, chunks, model=model: generate(question, chunks, model=f"ollama_chat/{model}"),
            questions, hits, module2.assess, progress=print)
        report["models"][model] = {"summary": evaluation.summarize(rows), "rows": rows}

    print_table({name: data["summary"] for name, data in report["models"].items()})
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_7.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
