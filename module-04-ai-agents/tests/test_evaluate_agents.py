"""Deterministic tests for the trajectory task set and its scorer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_4 = Path(__file__).parents[1]
if str(MODULE_4) not in sys.path:
    sys.path.insert(0, str(MODULE_4))

MODULE_PATH = MODULE_4 / "04-evaluating-agents" / "evaluate_agents.py"
spec = importlib.util.spec_from_file_location("module4_evaluate_agents", MODULE_PATH)
assert spec is not None and spec.loader is not None
evaluate_agents = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluate_agents
spec.loader.exec_module(evaluate_agents)

from rag.data import load_corpus  # noqa: E402 — Module 2 is on sys.path after bootstrap
from rag.pipeline import NOT_IN_SOURCES  # noqa: E402
from spike import Run  # noqa: E402

CHUNKS = {chunk.id: chunk for chunk in load_corpus()}
TEMPERATURE = "what-is-an-llm--temperature-how-much-randomness-you-allow"
NONDETERMINISM = "testing-prompts--living-with-nondeterminism"


def task(kind: str, sections: tuple[str, ...] = (), budget: int = 2):
    return evaluate_agents.AgentTask(
        id="t", kind=kind, request="request", expected_sections=sections, step_budget=budget
    )


def run(*, answer="Answer [1].", retrieved=(), attempted=0, valid=0, calls=1, error=None) -> Run:
    return Run(
        question="request",
        answerable=True,
        answer=answer,
        retrieved_ids=list(retrieved),
        searches=valid,
        attempted_calls=attempted,
        valid_calls=valid,
        model_calls=calls,
        seconds=1.0,
        error=error,
    )


def faithful(question, answer, hits):
    return "faithful", ""


def test_task_set_mixes_the_four_kinds_and_names_real_sections():
    tasks = evaluate_agents.load_tasks()
    sections = {chunk.section for chunk in CHUNKS.values()}
    kinds = [item.kind for item in tasks]

    assert 10 <= len(tasks) <= 14
    assert len({item.id for item in tasks}) == len(tasks)
    assert set(kinds) == {"no_tool", "one_search", "two_searches", "unanswerable"}
    assert kinds.count("unanswerable") == 1
    for item in tasks:
        assert set(item.expected_sections) <= sections
        assert len(item.expected_sections) == evaluate_agents.EXPECTED_SEARCHES[item.kind]
        assert item.step_budget >= 1


def test_load_tasks_rejects_unknown_sections(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(
        '[{"id": "x", "kind": "one_search", "request": "r", "expected_sections": ["nope"], "step_budget": 2}]'
    )
    with pytest.raises(ValueError, match="unknown section"):
        evaluate_agents.load_tasks(path)


def test_no_tool_task_passes_when_the_agent_answers_without_searching():
    score = evaluate_agents.score_task(task("no_tool", budget=1), run(answer="Hello!"), CHUNKS, faithful)

    assert score.tool_selection is True
    assert score.valid_calls == score.attempted_calls == 0
    assert score.within_budget is True
    assert score.section_reached is None
    assert score.answer_success is True


def test_no_tool_task_fails_tool_selection_and_budget_when_the_agent_searches():
    score = evaluate_agents.score_task(
        task("no_tool", budget=1), run(answer="Hello!", attempted=1, valid=1, calls=2), CHUNKS, faithful
    )

    assert score.tool_selection is False
    assert score.within_budget is False


def test_two_search_task_needs_both_sections_and_a_faithful_answer():
    both = [f"{TEMPERATURE}--0", f"{NONDETERMINISM}--0"]
    item = task("two_searches", (TEMPERATURE, NONDETERMINISM), budget=3)

    reached = evaluate_agents.score_task(item, run(retrieved=both, attempted=2, valid=2, calls=3), CHUNKS, faithful)
    half = evaluate_agents.score_task(item, run(retrieved=both[:1], attempted=1, valid=1, calls=2), CHUNKS, faithful)

    assert (reached.tool_selection, reached.section_reached, reached.answer_success) == (True, True, True)
    assert reached.verdict == "faithful"
    assert half.section_reached is False


def test_search_task_without_a_search_fails_selection_section_and_answer():
    score = evaluate_agents.score_task(
        task("one_search", (TEMPERATURE,)), run(answer="Use 0."), CHUNKS, lambda *_: ("uncited", "")
    )

    assert score.tool_selection is False
    assert score.section_reached is False
    assert score.answer_success is False
    assert score.verdict == "uncited"


def test_invalid_arguments_count_against_argument_validity():
    score = evaluate_agents.score_task(
        task("one_search", (TEMPERATURE,)),
        run(retrieved=[f"{TEMPERATURE}--0"], attempted=2, valid=1, calls=2),
        CHUNKS,
        faithful,
    )

    assert (score.valid_calls, score.attempted_calls) == (1, 2)


def test_unanswerable_task_succeeds_only_on_refusal():
    # Module 2's judge settles both cases without a model call: a refusal, and a citation with no sources.
    assess = evaluate_agents.load_module2_evaluation().assess
    item = task("unanswerable", budget=3)

    refused = evaluate_agents.score_task(item, run(answer=NOT_IN_SOURCES, attempted=1, valid=1, calls=2), CHUNKS, assess)
    guessed = evaluate_agents.score_task(item, run(answer="Kubernetes [1].", attempted=1, valid=1, calls=2), CHUNKS, assess)

    assert refused.tool_selection is True
    assert refused.section_reached is None
    assert refused.answer_success is True
    assert guessed.answer_success is False


def test_errored_run_fails_the_answer():
    score = evaluate_agents.score_task(
        task("no_tool", budget=1), run(answer="", error="GraphRecursionError: limit"), CHUNKS, faithful
    )

    assert score.answer_success is False


def test_summary_reports_each_metric_as_a_fraction():
    scores = [
        evaluate_agents.score_task(task("no_tool", budget=1), run(answer="Hi"), CHUNKS, faithful),
        evaluate_agents.score_task(
            task("one_search", (TEMPERATURE,)),
            run(retrieved=[f"{TEMPERATURE}--0"], attempted=2, valid=1, calls=3),
            CHUNKS,
            faithful,
        ),
    ]

    summary = evaluate_agents.summarize(scores)

    assert summary == {
        "tool_selection": "2/2",
        "argument_validity": "1/2",
        "within_budget": "1/2",
        "steps_used": 4,
        "step_budget": 3,
        "section_reached": "1/1",
        "answer_success": "2/2",
    }
