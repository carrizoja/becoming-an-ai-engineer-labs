"""Tests for the shared tracing setup. No Ollama, no Phoenix."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path

import pytest

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import tracing  # noqa: E402
from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402

PROPAGATION_SERVER = Path(__file__).resolve().parent / "propagation_server.py"
PROVIDER = TracerProvider()


def span(span_id, parent_id, name, start, end, kind="CHAIN"):
    return tracing.Span(span_id, parent_id, name, kind, start, end)


# ---------------------------------------------------------------- span tree


def test_span_tree_orders_children_by_start_and_indents_by_depth():
    spans = [
        span("tool", "root", "tools", 1.0, 1.05),
        span("model2", "root", "model", 1.1, 3.0),
        span("root", None, "LangGraph", 0.0, 3.0),
        span("search", "tool", "retrieve", 1.01, 1.04, "RETRIEVER"),
        span("model1", "root", "model", 0.0, 0.8),
    ]
    tree = tracing.span_tree(spans)
    assert [(line.depth, line.name) for line in tree] == [
        (0, "LangGraph"), (1, "model"), (1, "tools"), (2, "retrieve"), (1, "model")]
    assert tree[0].ms == 3000.0
    assert tree[3] == tracing.TreeLine(2, "retrieve", "RETRIEVER", 30.0)


def test_span_tree_puts_a_span_with_a_missing_parent_at_the_top():
    tree = tracing.span_tree([span("orphan", "not-exported", "retrieve", 0.0, 0.01)])
    assert tree == [tracing.TreeLine(0, "retrieve", "CHAIN", 10.0)]


def test_format_tree_indents_two_spaces_per_level():
    text = tracing.format_tree([tracing.TreeLine(0, "LangGraph", "CHAIN", 3610.4),
                                tracing.TreeLine(1, "tools", "CHAIN", 43.0)])
    assert text == "LangGraph (CHAIN) 3610.4 ms\n  tools (CHAIN) 43.0 ms"


# ---------------------------------------------------------------- tool span interceptor


def test_interceptor_makes_the_tool_span_current_during_the_call():
    tool_span = PROVIDER.get_tracer("test").start_span("search_course")
    seen = []

    async def handler(request):
        seen.append(trace.get_current_span())
        return "result"

    interceptor = tracing.tool_span_interceptor(get_span=lambda: tool_span)
    assert asyncio.run(interceptor("request", handler)) == "result"
    assert seen == [tool_span]
    assert trace.get_current_span() is not tool_span
    assert tool_span.is_recording(), "the interceptor must not end the tool span"


def test_interceptor_passes_through_without_a_tool_span():
    async def handler(request):
        return trace.get_current_span()

    interceptor = tracing.tool_span_interceptor(get_span=lambda: None)
    assert asyncio.run(interceptor("request", handler)) is trace.INVALID_SPAN


# ---------------------------------------------------------------- across the stdio boundary


def call_traced_search(use_instrumented_stdio: bool) -> tuple[str, str]:
    """Call the propagation server's tool inside a client span; return (client, server) trace ids."""
    from mcp import ClientSession, StdioServerParameters
    from openinference.instrumentation.mcp import MCPInstrumentor

    MCPInstrumentor().instrument(tracer_provider=PROVIDER)
    import mcp.client.stdio

    env = {**os.environ, "USE_INSTRUMENTED_STDIO": "1" if use_instrumented_stdio else "0"}
    params = StdioServerParameters(command=sys.executable, args=[str(PROPAGATION_SERVER)], env=env)

    async def run():
        async with mcp.client.stdio.stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                with PROVIDER.get_tracer("test").start_as_current_span("client") as client_span:
                    result = await session.call_tool("search_course", {"query": "anything"})
                return format(client_span.get_span_context().trace_id, "032x"), result.content[0].text

    client_id, text = asyncio.run(run())
    return client_id, re.search(r"trace_id=([0-9a-f]{32})", text).group(1)


def test_the_server_search_runs_in_the_client_trace():
    client_id, server_id = call_traced_search(use_instrumented_stdio=True)
    assert server_id == client_id


def test_without_the_instrumented_stdio_the_server_loses_the_trace():
    client_id, server_id = call_traced_search(use_instrumented_stdio=False)
    assert server_id == "0" * 32
    assert server_id != client_id


@pytest.fixture(autouse=True, scope="module")
def uninstrument_mcp():
    yield
    from openinference.instrumentation.mcp import MCPInstrumentor

    MCPInstrumentor().uninstrument()
