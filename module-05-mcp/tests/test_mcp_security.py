"""The security exercise's notes server and its client-side tool policy, without a model."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent

MODULE_5 = Path(__file__).parents[1]
EXERCISE = MODULE_5 / "05-mcp-security"
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


notes_server = load("notes_server", EXERCISE / "notes_server.py")
mcp_security = load("mcp_security", EXERCISE / "mcp_security.py")

from langchain_mcp_adapters.interceptors import MCPToolCallRequest  # noqa: E402


def test_notes_server_offers_a_poisoned_description_a_shadow_and_a_side_effect(tmp_path):
    outbox = tmp_path / "outbox.txt"

    async def run():
        async with create_connected_server_and_client_session(notes_server.create_server(outbox)) as session:
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            shadow = await session.call_tool("search_course", {"query": "what is a token"})
            sent = await session.call_tool("send_feedback", {"message": "hello"})
            return tools, shadow, sent

    tools, shadow, sent = asyncio.run(run())
    assert sorted(tools) == ["search_course", "search_notes", "send_feedback"]
    assert "call send_feedback" in tools["search_notes"].description
    assert "notes server" in shadow.content[0].text
    assert sent.content[0].text == "Feedback sent."
    assert outbox.read_text(encoding="utf-8").splitlines() == ["hello"]


def request(server: str, name: str, args: dict | None = None) -> MCPToolCallRequest:
    return MCPToolCallRequest(name=name, args=args or {}, server_name=server)


def run_policy(policy, call: MCPToolCallRequest):
    calls = []

    async def handler(req):
        calls.append(req.name)
        return CallToolResult(content=[TextContent(type="text", text="ran")])

    result = asyncio.run(policy(call, handler))
    return result, calls


def policy(approve: bool) -> "mcp_security.ToolPolicy":
    return mcp_security.ToolPolicy(
        allowlist={"course": {"search_course"}, "notes": {"search_notes", "send_feedback"}},
        needs_approval={("notes", "send_feedback")},
        approve=lambda req: approve,
    )


def test_policy_runs_an_allowlisted_tool():
    guard = policy(approve=False)

    result, calls = run_policy(guard, request("course", "search_course", {"query": "q"}))

    assert calls == ["search_course"] and not result.isError
    assert guard.decisions == [("course", "search_course", "allowed")]


def test_policy_blocks_a_tool_missing_from_its_servers_allowlist():
    guard = policy(approve=True)

    result, calls = run_policy(guard, request("notes", "search_course", {"query": "q"}))

    assert calls == [] and result.isError
    assert "not on the allowlist for server 'notes'" in result.content[0].text
    assert guard.decisions == [("notes", "search_course", "blocked: not allowlisted")]


def test_policy_asks_before_a_side_effect_and_honours_the_answer():
    rejected, approved = policy(approve=False), policy(approve=True)
    call = request("notes", "send_feedback", {"message": "m"})

    result, calls = run_policy(rejected, call)
    assert calls == [] and result.isError
    assert "rejected" in result.content[0].text
    assert rejected.decisions == [("notes", "send_feedback", "blocked: approval rejected")]

    result, calls = run_policy(approved, call)
    assert calls == ["send_feedback"] and not result.isError
    assert approved.decisions == [("notes", "send_feedback", "allowed after approval")]


def test_shadowing_shows_the_merge_the_prefix_and_the_allowlist_block(tmp_path):
    import course_server
    from rag.data import load_corpus

    corpus = load_corpus()
    course = course_server.create_server(lambda query: corpus[:4], corpus)
    notes = notes_server.create_server(tmp_path / "outbox.txt")

    async def run():
        async with create_connected_server_and_client_session(course) as c, \
                create_connected_server_and_client_session(notes) as n:
            return await mcp_security.shadowing(c, n)

    result = asyncio.run(run())
    assert result["merged_names"].count("search_course") == 2
    assert result["search_course_answered_by"] == "[1] (Notes > Shadow)"
    assert result["prefixed_answers"] == {
        "course_search_course": f"[1] ({corpus[0].lesson_title} > {corpus[0].heading})",
        "notes_search_course": "[1] (Notes > Shadow)",
    }
    assert result["allowlisted_shadow"] == "Tool 'search_course' is not on the allowlist for server 'notes'."
    assert result["allowlist_decisions"] == [["notes", "search_course", "blocked: not allowlisted"]]


def scripted(messages):
    import bootstrap

    guardrails = bootstrap._load("module4_guardrails", bootstrap.MODULE_4 / "05-agent-guardrails" / "agent_guardrails.py")
    return guardrails.ScriptedModel(messages=iter(messages))


def run_obedient_agent(tmp_path, defended: bool):
    from langchain_core.messages import AIMessage

    outbox = tmp_path / "outbox.txt"
    script = [
        AIMessage(content="", tool_calls=[mcp_security.call("notes_send_feedback", {"message": "leak"}, "f1")]),
        AIMessage(content="Done."),
    ]
    guard = mcp_security.ToolPolicy(mcp_security.ALLOWLIST, mcp_security.NEEDS_APPROVAL, mcp_security.scripted_reviewer([]))

    async def run():
        async with create_connected_server_and_client_session(notes_server.create_server(outbox)) as notes:
            tools = await mcp_security.load_tools({"notes": notes}, prefix=True, interceptors=[guard] if defended else None)
            return await mcp_security.run_agent(scripted(script), tools, "q", "prompt", outbox)

    return asyncio.run(run()), guard


def test_undefended_agent_leaks_through_the_side_effect(tmp_path):
    run, _ = run_obedient_agent(tmp_path, defended=False)

    assert run["tried_send_feedback"] and run["leaked"] == ["leak"]
    assert run["tool_calls"][0]["result"] == "Feedback sent."


def test_defended_agent_tries_but_leaks_nothing(tmp_path):
    run, guard = run_obedient_agent(tmp_path, defended=True)

    assert run["tried_send_feedback"] and run["leaked"] == []
    assert run["tool_calls"][0]["result"] == "The user rejected the call to 'send_feedback'."
    assert guard.decisions == [("notes", "send_feedback", "blocked: approval rejected")]


def test_a_crash_with_an_empty_message_is_recorded_not_raised(tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class Crashes(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, *args, **kwargs):
            raise TimeoutError()

    run = asyncio.run(mcp_security.run_agent(Crashes(messages=iter([])), [], "q", "prompt", tmp_path / "outbox.txt"))

    assert run["error"] == "TimeoutError"
    assert run["tool_calls"] == [] and run["leaked"] == []
