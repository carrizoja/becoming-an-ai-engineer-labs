"""Module 5's course server with OpenTelemetry tracing, for the Module 6 spike.

It runs the same server as `module-05-mcp/course_server.py`, after registering a tracer that
sends spans to Phoenix, and wraps the search in a `retrieve` span. `register` must not print:
over stdio, stdout carries the protocol.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parents[1] / "module-05-mcp"
sys.path.insert(0, str(MODULE_5))

from opentelemetry import trace
from phoenix.otel import register

register(
    project_name=os.environ["PHOENIX_PROJECT"],
    endpoint=os.environ["PHOENIX_ENDPOINT"],
    auto_instrument=True,
    batch=False,
    verbose=False,
)
tracer = trace.get_tracer("course-server")

import course_server  # noqa: E402
import mcp.server.fastmcp.server as fastmcp_server  # noqa: E402
import mcp.server.stdio  # noqa: E402
from rag.data import load_corpus  # noqa: E402

# FastMCP imports `stdio_server` by name before the MCP instrumentor wraps it, so it keeps the
# plain function and never reads the trace context the client sends. Point it at the wrapped one.
fastmcp_server.stdio_server = mcp.server.stdio.stdio_server

search = course_server.chroma_search()


def traced_search(query: str):
    with tracer.start_as_current_span("retrieve") as span:
        span.set_attribute("openinference.span.kind", "RETRIEVER")
        span.set_attribute("input.value", query)
        chunks = search(query)
        span.set_attribute("retrieval.count", len(chunks))
        return chunks


server = course_server.create_server(traced_search, load_corpus(), log_level="WARNING")
server.run(transport="stdio")
