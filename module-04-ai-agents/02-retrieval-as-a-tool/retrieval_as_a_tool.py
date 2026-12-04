"""Compare retrieval as an agent tool with Module 2's fixed RAG pipeline.

Run from the repository root:
    uv run module-04-ai-agents/02-retrieval-as-a-tool/retrieval_as_a_tool.py

The full 19-question run uses llama3.1:8b for answers and llama3.2 for Module 2's
faithfulness judge. Expect several minutes on a laptop.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

MODULE_4 = Path(__file__).resolve().parents[1]
if str(MODULE_4) not in sys.path:
    sys.path.insert(0, str(MODULE_4))

import bootstrap  # noqa: F401 — adds Module 2 to sys.path

from rag.adapters.chroma_store import ChromaStore
from rag.data import load_corpus, load_questions
from rag.pipeline import index
from spike import Run, answer_metrics, run_agent, run_fixed

MODEL = os.getenv("MODEL", "llama3.1:8b").removeprefix("ollama_chat/")
RESULTS_PATH = Path(__file__).with_name("results.json")


def print_question_rows(agent_runs: list[Run], fixed_runs: list[Run]) -> None:
    print("\nPer-question cost")
    print(f"{'#':>2}  {'agent calls':>11} {'agent s':>8} {'searches':>8} | {'fixed calls':>11} {'fixed s':>8}")
    for number, (agent, fixed) in enumerate(zip(agent_runs, fixed_runs), start=1):
        print(
            f"{number:>2}  {agent.model_calls:>11} {agent.seconds:>8.2f} {agent.searches:>8} | "
            f"{fixed.model_calls:>11} {fixed.seconds:>8.2f}"
        )


def print_metrics(name: str, metrics: dict[str, Any]) -> None:
    print(f"\n{name}")
    print(f"  recall@5:             {metrics['recall_at_5']:.2f}")
    print(f"  hit@5:                {metrics['hit_at_5']}")
    print(f"  questions searched:   {metrics['questions_searched']}")
    print(f"  searches/question:    {metrics['searches_per_question']:.2f}")
    print(f"  faithfulness:          {metrics['faithfulness']}")
    print(f"  refusal:              {metrics['refusal']}")
    print(f"  model calls/question: {metrics['model_calls_per_question']:.2f}")
    print(f"  seconds/question:     {metrics['seconds_per_question']:.2f}")


def main() -> int:
    chunks = load_corpus()
    questions = load_questions()
    store = ChromaStore(collection="module_04_retrieval_as_tool")
    index(store, chunks)
    try:
        agent_runs: list[Run] = []
        for number, question in enumerate(questions, start=1):
            run = run_agent(store, question, MODEL)
            agent_runs.append(run)
            print(
                f"Agent {number:>2}/{len(questions)}: searches={run.searches}, calls={run.model_calls}, "
                f"seconds={run.seconds:.1f}, error={run.error or '-'}",
                flush=True,
            )
        agent_metrics = answer_metrics(agent_runs, questions)

        print("\nRunning the fixed retrieve-then-answer pipeline...", flush=True)
        fixed_runs, fixed_metrics = run_fixed(store, questions, MODEL)

        print_question_rows(agent_runs, fixed_runs)
        print_metrics("Agent: retrieval is a tool", agent_metrics)
        print_metrics("Fixed pipeline: always retrieve once", fixed_metrics)

        RESULTS_PATH.write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "embedding_model": "nomic-embed-text",
                    "agent_metrics": agent_metrics,
                    "fixed_pipeline_metrics": fixed_metrics,
                    "agent_runs": [asdict(run) for run in agent_runs],
                    "fixed_pipeline_runs": [asdict(run) for run in fixed_runs],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {RESULTS_PATH}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
