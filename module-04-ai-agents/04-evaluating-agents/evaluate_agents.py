"""Score agent trajectories, not only final answers, on a labelled task set.

Run from the repository root:
    uv run module-04-ai-agents/04-evaluating-agents/evaluate_agents.py

Shorter probes:
    MAX_TASKS=3 uv run module-04-ai-agents/04-evaluating-agents/evaluate_agents.py
    VERSIONS=hand-written uv run module-04-ai-agents/04-evaluating-agents/evaluate_agents.py

Each task in agent_tasks.json names what a good trajectory looks like: whether a search
is needed, which course sections the searches must reach, a model-call budget, and
whether the answer should come from sources, need no tool, or be a refusal. The full run
scores all three agent versions from lesson 3 with llama3.1:8b and uses llama3.2 as
Module 2's faithfulness judge. Expect a few minutes on a laptop.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

MODULE_4 = Path(__file__).resolve().parents[1]
if str(MODULE_4) not in sys.path:
    sys.path.insert(0, str(MODULE_4))

import bootstrap  # noqa: F401 — adds Module 2 to sys.path
from bootstrap import load_module2_evaluation
from rag.data import Chunk, Question, load_corpus
from rag.pipeline import NOT_IN_SOURCES
from spike import Run

MODEL = os.getenv("MODEL", "llama3.1:8b").removeprefix("ollama_chat/")
MAX_TASKS = int(os.getenv("MAX_TASKS", "0"))
TASKS_PATH = MODULE_4 / "agent_tasks.json"
RESULTS_PATH = Path(__file__).with_name("results.json")

# How many searches each kind of task needs, which is also how many sections it must reach.
EXPECTED_SEARCHES = {"no_tool": 0, "one_search": 1, "two_searches": 2, "unanswerable": 0}
NEEDS_TOOL = {"no_tool": False, "one_search": True, "two_searches": True, "unanswerable": True}

Assess = Callable[[Question, str, list[Chunk]], tuple[str, str]]


@dataclass(frozen=True)
class AgentTask:
    id: str
    kind: str
    request: str
    expected_sections: tuple[str, ...]
    step_budget: int

    def question(self) -> Question:
        # Module 2's judge only reads `answerable`; section ids stand in for chunk ids here.
        return Question(self.request, self.expected_sections)


@dataclass
class TaskScore:
    task_id: str
    kind: str
    tool_selection: bool
    valid_calls: int
    attempted_calls: int
    steps: int
    step_budget: int
    within_budget: bool
    section_reached: bool | None
    answer_success: bool
    verdict: str


def load_tasks(path: Path = TASKS_PATH) -> list[AgentTask]:
    sections = {chunk.section for chunk in load_corpus()}
    tasks = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        item = AgentTask(
            id=raw["id"],
            kind=raw["kind"],
            request=raw["request"],
            expected_sections=tuple(raw["expected_sections"]),
            step_budget=int(raw["step_budget"]),
        )
        if item.kind not in EXPECTED_SEARCHES:
            raise ValueError(f"Task {item.id!r} has unknown kind {item.kind!r}")
        unknown = set(item.expected_sections) - sections
        if unknown:
            raise ValueError(f"Task {item.id!r} names unknown section(s): {sorted(unknown)}")
        tasks.append(item)
    return tasks


def score_task(task: AgentTask, run: Run, chunks_by_id: dict[str, Chunk], assess: Assess) -> TaskScore:
    """Score one trajectory. `assess` is Module 2's judge, passed in so tests need no model."""
    used_tool = run.attempted_calls > 0
    reached = {chunks_by_id[chunk_id].section for chunk_id in run.retrieved_ids}

    section_reached: bool | None = None
    if task.expected_sections:
        section_reached = set(task.expected_sections) <= reached

    if run.error:
        verdict = "error"
        answer_success = False
    elif task.kind == "no_tool":
        verdict = "direct answer" if run.answer and NOT_IN_SOURCES not in run.answer else "no answer"
        answer_success = verdict == "direct answer"
    else:
        hits = [chunks_by_id[chunk_id] for chunk_id in run.retrieved_ids]
        verdict, _ = assess(task.question(), run.answer, hits)
        expected = "correct refusal" if task.kind == "unanswerable" else "faithful"
        answer_success = verdict == expected

    return TaskScore(
        task_id=task.id,
        kind=task.kind,
        tool_selection=used_tool == NEEDS_TOOL[task.kind],
        valid_calls=run.valid_calls,
        attempted_calls=run.attempted_calls,
        steps=run.model_calls,
        step_budget=task.step_budget,
        within_budget=run.model_calls <= task.step_budget,
        section_reached=section_reached,
        answer_success=answer_success,
        verdict=verdict,
    )


def summarize(scores: list[TaskScore]) -> dict[str, Any]:
    with_sections = [score for score in scores if score.section_reached is not None]
    return {
        "tool_selection": f"{sum(score.tool_selection for score in scores)}/{len(scores)}",
        "argument_validity": f"{sum(s.valid_calls for s in scores)}/{sum(s.attempted_calls for s in scores)}",
        "within_budget": f"{sum(score.within_budget for score in scores)}/{len(scores)}",
        "steps_used": sum(score.steps for score in scores),
        "step_budget": sum(score.step_budget for score in scores),
        "section_reached": f"{sum(bool(s.section_reached) for s in with_sections)}/{len(with_sections)}",
        "answer_success": f"{sum(score.answer_success for score in scores)}/{len(scores)}",
    }


def load_langgraph_versions() -> ModuleType:
    """Load lesson 3's runners so all three versions share one tool, prompt, and model."""
    path = MODULE_4 / "03-agents-with-langgraph" / "agents_with_langgraph.py"
    spec = importlib.util.spec_from_file_location("module4_langgraph", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load lesson 3 from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe(runner: Callable[[Any, Question], Run]) -> Callable[[Any, Question], Run]:
    """A crashed run (for example LangGraph's recursion limit) is a failed trajectory, not a crash."""

    def run(store, question: Question) -> Run:
        started = time.perf_counter()
        try:
            return runner(store, question)
        except Exception as error:
            return Run(
                question=question.question,
                answerable=question.answerable,
                answer="",
                retrieved_ids=[],
                searches=0,
                attempted_calls=0,
                valid_calls=0,
                model_calls=0,
                seconds=time.perf_counter() - started,
                error=f"{type(error).__name__}: {str(error).splitlines()[0][:200]}",
            )

    return run


def mark(value: bool | None) -> str:
    return "-" if value is None else ("yes" if value else "no")


def print_task_rows(name: str, scores: list[TaskScore]) -> None:
    print(f"\n{name}")
    print(f"  {'task':<24} {'kind':<13} {'tool ok':>7} {'args':>5} {'steps':>6} {'section':>7}  answer")
    for score in scores:
        print(
            f"  {score.task_id:<24} {score.kind:<13} {mark(score.tool_selection):>7} "
            f"{score.valid_calls}/{score.attempted_calls:<3} {score.steps}/{score.step_budget:<4} "
            f"{mark(score.section_reached):>7}  {mark(score.answer_success)} ({score.verdict})"
        )


def print_summary(results: dict[str, dict[str, Any]]) -> None:
    print("\nTrajectory metrics per version")
    header = f"  {'version':<14} {'tool selection':>14} {'arg validity':>12} {'in budget':>9} " \
             f"{'steps/budget':>12} {'section':>7} {'answer':>6}"
    print(header)
    for name, summary in results.items():
        print(
            f"  {name:<14} {summary['tool_selection']:>14} {summary['argument_validity']:>12} "
            f"{summary['within_budget']:>9} {summary['steps_used']:>5}/{summary['step_budget']:<6} "
            f"{summary['section_reached']:>7} {summary['answer_success']:>6}"
        )


def main() -> int:
    from rag.adapters.chroma_store import ChromaStore
    from rag.pipeline import index
    from spike import run_agent

    tasks = load_tasks()
    if MAX_TASKS:
        tasks = tasks[:MAX_TASKS]
    chunks = load_corpus()
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    assess = load_module2_evaluation().assess
    langgraph = load_langgraph_versions()
    versions = {
        "hand-written": lambda store, question: run_agent(store, question, MODEL),
        "create_agent": langgraph.run_create_agent,
        "StateGraph": langgraph.run_state_graph,
    }
    selected = [name.strip() for name in os.getenv("VERSIONS", ",".join(versions)).split(",") if name.strip()]

    store = ChromaStore(collection="module_04_trajectories")
    index(store, chunks)
    started = time.perf_counter()
    try:
        summaries: dict[str, dict[str, Any]] = {}
        details: dict[str, Any] = {}
        for name in selected:
            runner = safe(versions[name])
            scores, runs = [], []
            for number, task in enumerate(tasks, start=1):
                run = runner(store, task.question())
                score = score_task(task, run, chunks_by_id, assess)
                runs.append(run)
                scores.append(score)
                print(
                    f"{name} {number:>2}/{len(tasks)} {task.id}: searches={run.searches} "
                    f"calls={run.model_calls} seconds={run.seconds:.1f} error={run.error or '-'}",
                    flush=True,
                )
            print_task_rows(name, scores)
            summaries[name] = summarize(scores)
            details[name] = {"scores": [asdict(s) for s in scores], "runs": [asdict(r) for r in runs]}

        print_summary(summaries)
        print(f"\nTotal time: {time.perf_counter() - started:.0f} seconds")
        RESULTS_PATH.write_text(
            json.dumps(
                {"model": MODEL, "tasks": len(tasks), "summaries": summaries, "versions": details},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {RESULTS_PATH}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
