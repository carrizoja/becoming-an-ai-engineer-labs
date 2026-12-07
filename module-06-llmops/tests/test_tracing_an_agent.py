"""Exercise 01: finding the question's trace among the project's traces. No Ollama, no Phoenix."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

MODULE_6 = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tracing_an_agent", MODULE_6 / "01-tracing" / "tracing_an_agent.py")
assert spec is not None and spec.loader is not None
exercise = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exercise
spec.loader.exec_module(exercise)

import tracing  # noqa: E402


def span(span_id, parent_id, name):
    return tracing.Span(span_id, parent_id, name, "CHAIN", 0.0, 1.0)


AGENT = [span("a", None, "LangGraph"), span("t", "a", "search_course"), span("r", "t", "retrieve")]


def test_picks_the_agent_trace_that_holds_the_server_search():
    other = [span("x", None, "health-check")]
    assert exercise.question_trace({"t1": other, "t2": AGENT}) is AGENT


def test_fails_when_the_server_search_is_in_another_trace():
    agent = AGENT[:2]
    with pytest.raises(RuntimeError, match=r"not in the agent's trace \(1 retrieve span\(s\) elsewhere\)"):
        exercise.question_trace({"agent": agent, "server": [span("r", None, "retrieve")]})


def test_fails_without_exactly_one_agent_trace():
    with pytest.raises(RuntimeError, match="expected one agent trace, found 0"):
        exercise.question_trace({"server": [span("r", None, "retrieve")]})
    with pytest.raises(RuntimeError, match="expected one agent trace, found 2"):
        exercise.question_trace({"one": AGENT, "two": AGENT})


def test_answer_text_joins_text_blocks():
    assert exercise.answer_text([AIMessage(content=[{"type": "text", "text": "A token "}, {"type": "text", "text": "is [1]."}])]) == "A token is [1]."
    assert exercise.answer_text([AIMessage(content="  plain  ")]) == "plain"
