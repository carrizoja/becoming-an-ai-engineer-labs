"""The MCP agent's messages become Module 4's Run, so both agents are scored the same way."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

MODULE_5 = Path(__file__).parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

spec = importlib.util.spec_from_file_location(
    "agents_as_mcp_clients", MODULE_5 / "03-agents-as-mcp-clients" / "agents_as_mcp_clients.py"
)
assert spec is not None and spec.loader is not None
exercise = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exercise
spec.loader.exec_module(exercise)

import course_server  # noqa: E402
from rag.data import Question, load_corpus  # noqa: E402

CORPUS = load_corpus()


def sources(chunks) -> str:
    """The server's own formatting, so a change to it breaks these tests instead of the metrics."""
    return course_server.format_results(chunks)


def call(call_id: str, args: dict) -> dict:
    return {"name": "search_course", "args": args, "id": call_id, "type": "tool_call"}


def test_run_from_messages_counts_searches_calls_and_unique_chunks():
    first, second = CORPUS[0:4], CORPUS[2:6]
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[call("1", {"query": "a"}), call("2", {"q": "bad"})]),
        ToolMessage(content=[{"type": "text", "text": sources(first)}], tool_call_id="1", name="search_course"),
        ToolMessage(content="Error: query is required", tool_call_id="2", name="search_course", status="error"),
        AIMessage(content="", tool_calls=[call("3", {"query": "b"})]),
        ToolMessage(content=sources(second), tool_call_id="3", name="search_course"),
        AIMessage(content="  The answer [1].  "),
    ]

    run = exercise.run_from_messages(Question("q", ("x",)), messages, CORPUS, 2.5)

    assert run.question == "q" and run.answerable
    assert run.answer == "The answer [1]."
    assert run.searches == 2 and run.valid_calls == 2
    assert run.attempted_calls == 3
    assert run.model_calls == 3
    assert run.retrieved_ids == [c.id for c in CORPUS[0:6]]
    assert run.seconds == 2.5 and run.error is None


def test_run_without_tool_calls_has_no_searches():
    messages = [HumanMessage(content="hi"), AIMessage(content="Hello.")]

    run = exercise.run_from_messages(Question("hi", ()), messages, CORPUS, 0.4)

    assert (run.searches, run.attempted_calls, run.model_calls, run.retrieved_ids) == (0, 0, 1, [])
    assert not run.answerable


def test_overhead_reports_means_and_difference_per_call():
    summary = exercise.overhead([0.010, 0.030], [0.040, 0.060], identical=2)

    assert summary == {
        "calls": 2,
        "identical_results": "2/2",
        "in_process_seconds_per_call": 0.02,
        "mcp_seconds_per_call": 0.05,
        "added_seconds_per_call": 0.03,
    }


def test_error_run_handles_an_exception_with_an_empty_message():
    run = exercise.error_run(Question("q", ("x",)), 1.5, TimeoutError())

    assert run.error == "TimeoutError" and run.seconds == 1.5 and run.answer == ""
