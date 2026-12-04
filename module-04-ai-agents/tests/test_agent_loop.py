"""Deterministic tests for the hand-written agent loop."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).parents[1] / "01-agent-loop" / "agent_loop.py"
spec = importlib.util.spec_from_file_location("module4_agent_loop", MODULE_PATH)
assert spec is not None and spec.loader is not None
agent_loop = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = agent_loop
spec.loader.exec_module(agent_loop)


class Message:
    def __init__(self, *, content: str = "", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self):
        return {"role": "assistant", "content": self.content, "tool_calls": self.tool_calls}


def response(message: Message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def tool_call(name: str = "get_weather"):
    return SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name=name, arguments=json.dumps({"city": "Lisbon"})),
    )


def test_agent_carries_state_runs_registry_tool_and_stops_on_text(monkeypatch):
    replies = iter([response(Message(tool_calls=[tool_call()])), response(Message(content="Bring an umbrella."))])
    monkeypatch.setattr(agent_loop, "completion", lambda **_: next(replies))

    answer, state = agent_loop.run_agent("Do I need an umbrella?")

    assert answer == "Bring an umbrella."
    assert state.model_calls == 2
    assert state.tool_calls == 1
    assert state.messages[-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "name": "get_weather",
        "content": json.dumps(
            {"city": "Lisbon", "condition": "rain", "temperature_c": 16, "chance_of_rain": 0.8}
        ),
    }


def test_agent_enforces_model_call_cap(monkeypatch):
    monkeypatch.setattr(agent_loop, "MAX_MODEL_CALLS", 1)
    monkeypatch.setattr(agent_loop, "completion", lambda **_: response(Message(tool_calls=[tool_call()])))

    with pytest.raises(RuntimeError, match="1-model-call cap"):
        agent_loop.run_agent()
