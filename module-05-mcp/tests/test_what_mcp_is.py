"""The message tap records exactly one request and one response for one tool call."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import anyio

MODULE_5 = Path(__file__).parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import course_server  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.shared.memory import create_client_server_memory_streams  # noqa: E402
from rag.data import load_corpus  # noqa: E402

spec = importlib.util.spec_from_file_location("what_mcp_is", MODULE_5 / "01-what-mcp-is" / "what_mcp_is.py")
assert spec is not None and spec.loader is not None
what_mcp_is = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = what_mcp_is
spec.loader.exec_module(what_mcp_is)

CORPUS = load_corpus()


def test_tap_records_one_call_and_passes_messages_through():
    server = course_server.create_server(lambda query: CORPUS[:2], CORPUS)
    log = what_mcp_is.MessageLog()

    async def run():
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as group:
                low_level = server._mcp_server
                group.start_soon(
                    low_level.run, server_streams[0], server_streams[1], low_level.create_initialization_options()
                )
                async with what_mcp_is.tapped(*client_streams, log) as streams:
                    async with ClientSession(*streams) as session:
                        await session.initialize()
                        await session.list_tools()
                        log.recording = True
                        result = await session.call_tool("search_course", {"query": "q"})
                        log.recording = False
                group.cancel_scope.cancel()
        return result

    result = asyncio.run(run())
    assert result.content[0].text == course_server.format_results(CORPUS[:2])
    assert [direction for direction, _ in log.messages] == ["client -> server", "server -> client"]
    request, response = (message for _, message in log.messages)
    assert request["method"] == "tools/call"
    assert request["params"] == {"name": "search_course", "arguments": {"query": "q"}}
    assert response["id"] == request["id"]
    assert response["result"]["content"][0]["text"] == result.content[0].text


def test_preview_shortens_long_strings_only():
    message = {"id": 1, "result": {"content": [{"type": "text", "text": "x" * 400}]}}
    shown = json.loads(what_mcp_is.preview(message))
    assert shown["id"] == 1
    assert shown["result"]["content"][0]["type"] == "text"
    assert shown["result"]["content"][0]["text"] == "x" * what_mcp_is.PREVIEW + "... (400 characters)"
