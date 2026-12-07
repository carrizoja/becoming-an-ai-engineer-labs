"""A stdio MCP server whose search returns the trace id it runs under, for test_tracing.py.

With `USE_INSTRUMENTED_STDIO=0` it skips `tracing.use_instrumented_stdio()`, to show the
context is lost without it. Needs no Ollama: the search is fake.
"""

import os
import sys
from pathlib import Path

MODULE_6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_6))

# Import order as in `tracing.register_tracing`: importing `phoenix.otel` already imports FastMCP,
# before the instrumentor can wrap `stdio_server`.
import phoenix.otel  # noqa: E402, F401
from openinference.instrumentation.mcp import MCPInstrumentor  # noqa: E402

MCPInstrumentor().instrument()

import tracing  # noqa: E402

if os.getenv("USE_INSTRUMENTED_STDIO", "1") == "1":
    tracing.use_instrumented_stdio()

import bootstrap  # noqa: E402
from opentelemetry import trace  # noqa: E402
from rag.data import Chunk, load_corpus  # noqa: E402

course_server = bootstrap.load_course_server()


def search(query: str) -> list[Chunk]:
    trace_id = format(trace.get_current_span().get_span_context().trace_id, "032x")
    return [Chunk(id="trace--1", lesson="trace", lesson_title="Trace", heading="Trace", text=f"trace_id={trace_id}")]


course_server.create_server(search, load_corpus(), log_level="WARNING").run(transport="stdio")
