"""Exercise 02: percentiles, the time breakdown, trace order, and pricing. No Ollama, no Phoenix."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_6 = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("latency_and_cost", MODULE_6 / "02-latency-and-cost" / "latency_and_cost.py")
assert spec is not None and spec.loader is not None
exercise = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exercise
spec.loader.exec_module(exercise)

import tracing  # noqa: E402


def span(span_id, parent_id, name, kind, start, end):
    return tracing.Span(span_id, parent_id, name, kind, start, end)


def test_percentile_is_nearest_rank():
    values = [float(n) for n in range(1, 20)]  # 19 values, as in the run
    assert exercise.percentile(values, 50) == 10.0
    assert exercise.percentile(values, 95) == 19.0
    assert exercise.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert exercise.percentile([5.0], 95) == 5.0
    with pytest.raises(ValueError):
        exercise.percentile([], 50)


def test_time_breakdown_splits_the_tool_call_into_search_and_transport():
    spans = [
        span("root", None, "LangGraph", "CHAIN", 0.0, 3.0),
        span("m1", "root", "ChatOllama", "LLM", 0.0, 0.8),
        span("tool", "root", "search_course", "TOOL", 0.9, 0.95),
        span("r", "tool", "retrieve", "RETRIEVER", 0.91, 0.94),
        span("m2", "root", "ChatOllama", "LLM", 1.0, 2.9),
    ]
    parts = exercise.time_breakdown(spans)
    assert parts == pytest.approx({"total": 3000.0, "model": 2700.0, "search": 30.0, "transport": 20.0, "agent": 250.0})
    assert parts["model"] + parts["search"] + parts["transport"] + parts["agent"] == pytest.approx(parts["total"])


def test_agent_traces_keep_question_order_and_skip_other_traces():
    first = [span("a", None, "LangGraph", "CHAIN", 1.0, 2.0)]
    second = [span("b", None, "LangGraph", "CHAIN", 5.0, 6.0)]
    other = [span("c", None, "retrieve", "RETRIEVER", 0.0, 0.1)]
    assert exercise.agent_traces({"z": second, "y": other, "x": first}) == [first, second]


def test_cost_uses_prices_per_million_tokens():
    price = {"input_per_million": 0.10, "output_per_million": 0.50}
    assert exercise.cost(1_000_000, 0, price) == pytest.approx(0.10)
    assert exercise.cost(921.3, 100.7, price) == pytest.approx(0.00014248)


def test_prices_file_is_dated_and_sourced():
    prices = exercise.load_prices()
    assert prices["checked"] == "2026-12-07"
    assert [row["model"] for row in prices["models"]] == ["Claude Haiku 5.5", "Claude Sonnet 5.5", "gpt-6.2-astra"]
    assert all(row["source"].startswith("https://") for row in prices["models"])


def test_load_prices_names_a_missing_field(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"checked": "x", "models": [{"model": "M", "input_per_million": 1, "source": "s"}]}))
    with pytest.raises(ValueError, match=r"prices.json: M is missing \['output_per_million'\]"):
        exercise.load_prices(path)
