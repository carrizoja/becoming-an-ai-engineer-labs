"""In-memory tests for the course MCP server: a real client session, no subprocess, no Ollama."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

MODULE_5 = Path(__file__).parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap  # noqa: E402
import course_server  # noqa: E402
from mcp.shared.exceptions import McpError  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402
from rag.data import load_corpus  # noqa: E402
from rag.pipeline import INSTRUCTIONS  # noqa: E402

CORPUS = load_corpus()
QUERIES = ["what is a token", "how does temperature change the output", "few-shot examples"]


def fake_search(query: str) -> list:
    """Deterministic stand-in for Chroma: a fixed slice of the corpus per query."""
    start = sum(map(ord, query)) % (len(CORPUS) - course_server.K_TOOL)
    return CORPUS[start : start + course_server.K_TOOL]


def session_run(check):
    async def run():
        server = course_server.create_server(fake_search, CORPUS)
        async with create_connected_server_and_client_session(server) as session:
            return await check(session)

    return asyncio.run(run())


def test_lists_the_three_primitives():
    async def check(session):
        tools = (await session.list_tools()).tools
        templates = (await session.list_resource_templates()).resourceTemplates
        prompts = (await session.list_prompts()).prompts
        return tools, templates, prompts

    tools, templates, prompts = session_run(check)
    assert [tool.name for tool in tools] == ["search_course"]
    assert tools[0].description == "Search course lessons using a focused semantic query."
    assert tools[0].inputSchema["required"] == ["query"]
    assert tools[0].inputSchema["properties"]["query"]["type"] == "string"
    assert [t.uriTemplate for t in templates] == ["lesson://{slug}"]
    assert [p.name for p in prompts] == ["cite_sources"]
    assert {a.name for a in prompts[0].arguments} == {"question", "sources"}


def test_search_course_returns_numbered_sources():
    query = QUERIES[0]

    async def check(session):
        return await session.call_tool("search_course", {"query": query})

    result = session_run(check)
    assert result.isError is False
    text = result.content[0].text
    expected = fake_search(query)
    assert text == course_server.format_results(expected)
    assert text.startswith(f"[1] ({expected[0].lesson_title} > {expected[0].heading})\n")
    assert f"[{course_server.K_TOOL}] (" in text


def test_search_course_matches_module4_tool(monkeypatch):
    """Same retrieval, same text: Module 4's in-process tool and the MCP tool agree on each query."""
    _, module4_langgraph = bootstrap.load_module4()
    requested_k = []

    def module4_retrieve(store, query, k):
        requested_k.append(k)
        return [(chunk, 0.0) for chunk in fake_search(query)]

    monkeypatch.setattr(module4_langgraph, "retrieve", module4_retrieve)

    async def check(session):
        return [(await session.call_tool("search_course", {"query": q})).content[0].text for q in QUERIES]

    mcp_texts = session_run(check)
    for query, mcp_text in zip(QUERIES, mcp_texts):
        in_process = module4_langgraph.search_tool(None, [], {"valid": 0})
        assert in_process.invoke({"query": query}) == mcp_text
    # Both tools ask for the same number of chunks, so equal text is not an artifact of the stub.
    assert requested_k == [course_server.K_TOOL] * len(QUERIES)
    assert module4_langgraph.K_TOOL == course_server.K_TOOL


def test_reads_a_lesson_resource():
    async def check(session):
        return await session.read_resource("lesson://what-is-an-llm")

    contents = session_run(check).contents
    lesson = [c for c in CORPUS if c.lesson == "what-is-an-llm"]
    assert contents[0].mimeType == "text/markdown"
    assert contents[0].text.startswith(f"# {lesson[0].lesson_title}\n\n## {lesson[0].heading}")
    assert all(chunk.text in contents[0].text for chunk in lesson)


def test_lesson_index_is_a_listed_resource():
    async def check(session):
        listed = (await session.list_resources()).resources
        read = await session.read_resource("lesson://index")
        return listed, read.contents

    listed, contents = session_run(check)
    assert [str(resource.uri) for resource in listed] == ["lesson://index"]
    lines = contents[0].text.splitlines()
    assert len(lines) == len({chunk.lesson for chunk in CORPUS})
    assert lines[0] == f"{CORPUS[0].lesson}: {CORPUS[0].lesson_title}"


def test_unknown_lesson_is_an_error():
    async def check(session):
        with pytest.raises(McpError) as error:
            await session.read_resource("lesson://no-such-lesson")
        return error.value

    assert "Unknown lesson: no-such-lesson" in str(session_run(check))


def test_cite_sources_prompt_uses_module2_instructions():
    async def check(session):
        return await session.get_prompt("cite_sources", {"question": "What is a token?", "sources": "[1] (A > B)\ntext"})

    messages = session_run(check).messages
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content.text == (
        f"Sources:\n\n[1] (A > B)\ntext\n\nQuestion: What is a token?\n\n{INSTRUCTIONS}"
    )


def log_exception(error: Exception, message: str) -> None:
    import logging

    try:
        raise error
    except Exception:
        logging.getLogger("mcp.server.streamable_http").exception(message)


def test_drops_only_the_sdk_closed_stream_error_logged_at_session_end(caplog):
    import anyio

    log_exception(anyio.ClosedResourceError(), "Error in standalone SSE writer")
    assert caplog.records == []

    log_exception(RuntimeError("broken"), "Error in standalone SSE writer")
    log_exception(anyio.ClosedResourceError(), "Error in SSE writer")
    assert [r.getMessage() for r in caplog.records] == ["Error in standalone SSE writer", "Error in SSE writer"]


def test_http_requires_the_bearer_token_when_one_is_set():
    from starlette.testclient import TestClient

    server = course_server.create_server(fake_search, CORPUS, token="secret-token")
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}

    with TestClient(server.streamable_http_app(), base_url="http://127.0.0.1:8765") as client:
        missing = client.post("/mcp", json=body, headers=headers)
        wrong = client.post("/mcp", json=body, headers={**headers, "Authorization": "Bearer nope"})
        right = client.post("/mcp", json=body, headers={**headers, "Authorization": "Bearer secret-token"})

    assert missing.status_code == 401 and "Bearer" in missing.headers["www-authenticate"]
    assert wrong.status_code == 401
    assert right.status_code == 200


def test_http_needs_no_token_when_none_is_set():
    from starlette.testclient import TestClient

    server = course_server.create_server(fake_search, CORPUS)
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}

    with TestClient(server.streamable_http_app(), base_url="http://127.0.0.1:8765") as client:
        assert client.post("/mcp", json=body, headers=headers).status_code == 200
