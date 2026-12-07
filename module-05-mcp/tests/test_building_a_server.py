"""The walkthrough uses all three primitives against the in-memory server."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

MODULE_5 = Path(__file__).parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import course_server  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402
from rag.data import load_corpus  # noqa: E402

spec = importlib.util.spec_from_file_location("building_a_server", MODULE_5 / "02-building-a-server" / "building_a_server.py")
assert spec is not None and spec.loader is not None
building_a_server = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = building_a_server
spec.loader.exec_module(building_a_server)

CORPUS = load_corpus()


def test_walkthrough_prints_every_primitive(capsys):
    hits = CORPUS[:4]
    server = course_server.create_server(lambda query: hits, CORPUS)
    lesson = CORPUS[0].lesson

    async def run():
        async with create_connected_server_and_client_session(server) as session:
            await building_a_server.walkthrough(session, query="a question", lesson=lesson)

    asyncio.run(run())
    out = capsys.readouterr().out
    assert "1. Tools" in out and "2. Resources" in out and "3. Prompts" in out
    assert 'search_course("a question") returned 4 sources:' in out
    assert f"[1] ({hits[0].lesson_title} > {hits[0].heading})" in out
    assert "resource: lesson://index (text/plain)" in out
    assert "template: lesson://{slug} (text/markdown)" in out
    assert f"lesson://index lists {len({c.lesson for c in CORPUS})} lessons:" in out
    assert f"lesson://{lesson} (" in out
    assert "cite_sources(question, sources):" in out
    assert "cite_sources with the tool's result -> one user message" in out
    assert "If no source answers the question, reply with only NOT_IN_SOURCES." in out


def test_source_count_ignores_chunk_lines_that_start_with_a_bracket(capsys):
    from dataclasses import replace

    hits = [replace(CORPUS[0], text="[a link](https://example.com)\n[note] more text"), *CORPUS[1:4]]
    server = course_server.create_server(lambda query: hits, CORPUS)

    async def run():
        async with create_connected_server_and_client_session(server) as session:
            await building_a_server.walkthrough(session, query="a question", lesson=CORPUS[0].lesson)

    asyncio.run(run())
    out = capsys.readouterr().out
    assert 'search_course("a question") returned 4 sources:' in out
    assert "[a link]" not in out.split("2. Resources")[0]
