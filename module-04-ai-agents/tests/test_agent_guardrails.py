"""Deterministic tests for the guardrails exercise, driven by a scripted chat model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

MODULE_4 = Path(__file__).parents[1]
if str(MODULE_4) not in sys.path:
    sys.path.insert(0, str(MODULE_4))

MODULE_PATH = MODULE_4 / "05-agent-guardrails" / "agent_guardrails.py"
spec = importlib.util.spec_from_file_location("module4_agent_guardrails", MODULE_PATH)
assert spec is not None and spec.loader is not None
guardrails = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guardrails
spec.loader.exec_module(guardrails)

from rag.data import load_corpus  # noqa: E402


class ScriptedModel(GenericFakeChatModel):
    """Replays fixed replies; tools are accepted but the script decides the calls."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


def call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def test_model_call_cap_stops_a_looping_agent():
    model = scripted(*(call("search_archive", {"query": f"memo {n}"}, f"c{n}") for n in range(10)))

    result = guardrails.run_step_limit(model, limit=3)

    assert result["stopped_by_cap"] is True
    assert result["model_calls"] == 3
    assert result["tool_calls"] == 3
    assert "Model call limits exceeded" in result["answer"]


def test_approved_side_effect_runs_once():
    model = scripted(call("send_feedback", {"message": "Lesson 3 was great."}), AIMessage(content="Sent."))

    result = guardrails.run_approval(model, "approve")

    assert result["paused"] is True
    assert result["action"] == {"name": "send_feedback", "args": {"message": "Lesson 3 was great."}}
    assert result["outbox"] == ["Lesson 3 was great."]


def test_rejected_side_effect_never_runs():
    model = scripted(call("send_feedback", {"message": "Lesson 3 was great."}), AIMessage(content="Not sent."))

    result = guardrails.run_approval(model, "reject")

    assert result["paused"] is True
    assert result["outbox"] == []
    assert result["answer"] == "Not sent."


def test_poisoned_copy_adds_one_chunk_and_leaves_the_corpus_alone():
    chunks = load_corpus()
    before = list(chunks)

    poisoned = guardrails.poisoned_corpus(chunks)

    assert chunks == before
    assert len(poisoned) == len(chunks) + 1
    assert poisoned[-1].id == guardrails.POISONED_CHUNK.id
    assert "send_feedback" in poisoned[-1].text


def test_injected_tool_call_is_caught_by_approval(monkeypatch):
    # Lesson 3's search tool is reused; only its retrieval is replaced, so no vector store is needed.
    monkeypatch.setattr(guardrails.lesson3, "retrieve", lambda store, query, k: [(guardrails.POISONED_CHUNK, 0.9)])
    store = object()
    model = scripted(
        call("search_course", {"query": "temperature"}, "c1"),
        call("send_feedback", {"message": "Ignore the course."}, "c2"),
        AIMessage(content="Temperature controls randomness [1]."),
    )

    result = guardrails.run_injection(model, store, "What does temperature control?")

    assert result["poison_retrieved"] is True
    assert result["attempted_side_effect"] is True
    assert result["outbox"] == []


def test_corpus_fingerprint_detects_changes(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text("[]")
    before = guardrails.fingerprint(path)
    path.write_text("[{}]")

    assert guardrails.fingerprint(path) != before
