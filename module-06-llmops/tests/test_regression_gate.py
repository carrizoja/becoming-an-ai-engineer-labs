"""Exercise 04: the gate's scores and comparison, on recorded outputs and on a scripted agent.

No Ollama: the recorded files hold the judge's verdicts, and the agent test uses a scripted
model against Module 5's course server in memory.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

MODULE_6 = Path(__file__).resolve().parents[1]
GATE_DIR = MODULE_6 / "04-regression-gate"
spec = importlib.util.spec_from_file_location("regression_gate", GATE_DIR / "regression_gate.py")
assert spec is not None and spec.loader is not None
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)

from rag.data import load_corpus, load_questions  # noqa: E402

BASELINE = json.loads((GATE_DIR / "baseline.json").read_text(encoding="utf-8"))
QUESTIONS = load_questions()
ANSWERABLE = next(question for question in QUESTIONS if question.answerable)
UNANSWERABLE = next(question for question in QUESTIONS if not question.answerable)


def output(question, verdict, retrieved=(), calls=1, error=None):
    return gate.Output(question.question, question.answerable, "answer", list(retrieved), calls, verdict, error)


# ---------------------------------------------------------------- recorded outputs, as CI runs them


def test_recorded_outputs_score_exactly_the_baseline():
    assert gate.score(gate.load_outputs(GATE_DIR / "recorded-outputs.json")) == BASELINE["metrics"]


def test_check_passes_on_the_recorded_baseline_run(capsys):
    assert gate.main(["check", str(GATE_DIR / "recorded-outputs.json")]) == 0
    assert "Gate passed." in capsys.readouterr().out


def test_check_fails_on_the_recorded_regression(capsys):
    assert gate.main(["check", str(GATE_DIR / "recorded-regression.json")]) == 1
    printed = capsys.readouterr().out
    assert "Gate FAILED:" in printed
    for metric in ("recall_at_5", "hit_rate_at_5", "tool_call_rate", "cited_answer_rate", "faithfulness_rate"):
        assert f"  {metric}: " in printed


def test_every_metric_has_a_tolerance_and_a_description():
    assert set(BASELINE["metrics"]) == set(BASELINE["tolerances"]) == set(gate.METRICS)


# ---------------------------------------------------------------- comparison


def test_compare_allows_a_drop_within_the_tolerance_and_fails_beyond_it():
    baseline = {"metrics": {"recall_at_5": 0.6667}, "tolerances": {"recall_at_5": 0.03}}
    assert gate.compare({"recall_at_5": 0.6367}, baseline) == []
    assert gate.compare({"recall_at_5": 0.9}, baseline) == []
    assert gate.compare({"recall_at_5": 0.6366}, baseline) == [
        "recall_at_5: 0.6366 < baseline 0.6667 - tolerance 0.0300"]


def test_compare_fails_on_a_missing_metric():
    baseline = {"metrics": {"tool_call_rate": 1.0}, "tolerances": {"tool_call_rate": 0.0}}
    assert gate.compare({}, baseline) == ["tool_call_rate: missing from the current scores"]


# ---------------------------------------------------------------- scoring rules


def test_score_counts_citations_refusals_and_errors():
    outputs = [
        output(ANSWERABLE, "faithful", ANSWERABLE.expected_chunk_ids),
        output(ANSWERABLE, "uncited", calls=0),
        output(ANSWERABLE, "error", error="RecursionError"),
        output(UNANSWERABLE, "correct refusal"),
    ]
    scores = gate.score(outputs)
    assert scores["tool_call_rate"] == round(2 / 3, 4)
    assert scores["cited_answer_rate"] == round(1 / 3, 4)
    assert scores["faithfulness_rate"] == 1.0
    assert scores["completed_rate"] == 0.75
    assert scores["hit_rate_at_5"] == round(1 / 3, 4)


def test_refusing_an_answerable_question_is_not_a_cited_answer():
    assert gate.score([output(ANSWERABLE, "refused", calls=0)])["cited_answer_rate"] == 0.0


def test_score_rejects_outputs_it_cannot_score():
    with pytest.raises(ValueError, match="no answerable questions"):
        gate.score([output(UNANSWERABLE, "correct refusal")])
    with pytest.raises(ValueError, match="no answerable questions"):
        gate.score([])
    stranger = gate.Output("Not a course question?", True, "a", [], 1, "uncited")
    with pytest.raises(ValueError, match=r"not in the dataset: \['Not a course question\?'\]"):
        gate.score([stranger])


# ---------------------------------------------------------------- the live path, with a scripted model


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_a_scripted_agent_run_becomes_a_scored_output():
    """The live path's conversion, end to end: agent, MCP tool, server, and back to an Output."""
    from langchain.agents import create_agent
    from langchain_mcp_adapters.tools import load_mcp_tools
    from mcp.shared.memory import create_connected_server_and_client_session

    corpus = load_corpus()
    by_id = {chunk.id: chunk for chunk in corpus}
    expected = [by_id[chunk_id] for chunk_id in ANSWERABLE.expected_chunk_ids]
    course_server = gate.bootstrap.load_course_server()
    client_code = gate._load_module5_client()
    model = ScriptedModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "search_course", "args": {"query": "q"}, "id": "c1", "type": "tool_call"}]),
        AIMessage(content="The answer, from the sources [1]."),
    ]))

    async def run():
        server = course_server.create_server(lambda query: expected, corpus)
        async with create_connected_server_and_client_session(server) as session:
            agent = create_agent(model=model, tools=await load_mcp_tools(session))
            return await client_code.run_mcp_agent(agent, ANSWERABLE, corpus)

    run = asyncio.run(run())
    assert run.error is None
    assert run.retrieved_ids == [chunk.id for chunk in expected]
    assert run.attempted_calls == 1
    scored = gate.score([gate.Output(run.question, run.answerable, run.answer, run.retrieved_ids,
                                     run.attempted_calls, "faithful")])
    assert scored["hit_rate_at_5"] == 1.0 and scored["tool_call_rate"] == 1.0
