"""Tracing setup shared by the Module 6 exercises: a local Phoenix, OpenInference, and the span tree.

Three things make one question one trace, from the agent through the MCP server's search:

1. `register_tracing` runs before LangChain or the MCP adapter is imported. The instrumentors
   replace functions on their modules; a module that already imported a function by name keeps
   the original.
2. The server calls `use_instrumented_stdio`. FastMCP imports `stdio_server` by name, and importing
   `phoenix.otel` already imports FastMCP, so FastMCP keeps the uninstrumented function and the
   server never reads the trace context the client sends.
3. The client loads its tools with `tool_span_interceptor()`. The LangChain instrumentor records
   spans through callbacks but does not make them current, so the MCP client would send no context.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PHOENIX_HOST = "127.0.0.1"
PHOENIX_PORT = int(os.getenv("PHOENIX_PORT", "6006"))
PHOENIX_GRPC_PORT = int(os.getenv("PHOENIX_GRPC_PORT", "4317"))


def phoenix_url(port: int = PHOENIX_PORT) -> str:
    return f"http://{PHOENIX_HOST}:{port}"


@contextmanager
def phoenix(port: int = PHOENIX_PORT, timeout: float = 90) -> Iterator[str]:
    """Run a Phoenix server on 127.0.0.1 for the duration of the block, with its data in a
    temporary folder, and stop it on the way out. Yields its URL."""
    with tempfile.TemporaryDirectory(prefix="phoenix-") as working_dir:
        env = {**os.environ, "PHOENIX_HOST": PHOENIX_HOST, "PHOENIX_PORT": str(port),
               "PHOENIX_GRPC_PORT": str(PHOENIX_GRPC_PORT), "PHOENIX_WORKING_DIR": working_dir}
        with open(Path(working_dir) / "phoenix.log", "w") as log:
            process = subprocess.Popen([sys.executable, "-m", "phoenix.server.main", "serve"],
                                       env=env, stdout=subprocess.DEVNULL, stderr=log)
        url = phoenix_url(port)
        try:
            _wait_until_healthy(url, process, timeout)
            print(f"Phoenix is running on {url} (gRPC {PHOENIX_GRPC_PORT})", flush=True)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            print("Phoenix stopped", flush=True)


def _wait_until_healthy(url: str, process: subprocess.Popen, timeout: float) -> None:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"Phoenix exited with code {process.returncode}; is port {url} already in use?")
        try:
            with urllib.request.urlopen(f"{url}/healthz", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Phoenix did not answer on {url} within {timeout:.0f} s")


def register_tracing(project: str, endpoint: str | None = None):
    """Send OpenInference spans to Phoenix and instrument LangChain and MCP. Call it before
    importing LangChain or the MCP adapter. `verbose=False` keeps stdout clean, which a stdio
    MCP server needs: stdout is its protocol channel."""
    from phoenix.otel import register

    return register(project_name=project, endpoint=endpoint or f"{phoenix_url()}/v1/traces",
                    auto_instrument=True, batch=False, verbose=False)


def use_instrumented_stdio() -> None:
    """Point FastMCP at the instrumented `stdio_server`, so a stdio server reads the client's
    trace context. Call it after `register_tracing` (or `MCPInstrumentor().instrument()`)."""
    import mcp.server.fastmcp.server as fastmcp_server
    import mcp.server.stdio

    fastmcp_server.stdio_server = mcp.server.stdio.stdio_server


def tool_span_interceptor(get_span: Callable[[], Any] | None = None):
    """A `langchain-mcp-adapters` tool interceptor that makes the current LangChain tool span the
    current OpenTelemetry span while the tool call is sent, so the MCP instrumentor can attach
    its trace context to the request. `get_span` defaults to OpenInference's `get_current_span`."""
    from opentelemetry import trace

    if get_span is None:
        from openinference.instrumentation.langchain import get_current_span as get_span

    async def in_tool_span(request, handler):
        span = get_span()
        if span is None:
            return await handler(request)
        with trace.use_span(span, end_on_exit=False):
            return await handler(request)

    return in_tool_span


# ---------------------------------------------------------------- reading spans back


@dataclass(frozen=True)
class Span:
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    start: float  # seconds since the epoch
    end: float

    @property
    def ms(self) -> float:
        return (self.end - self.start) * 1000


@dataclass(frozen=True)
class TreeLine:
    depth: int
    name: str
    kind: str
    ms: float


def span_tree(spans: list[Span]) -> list[TreeLine]:
    """Order one trace's spans depth first, children by start time. A span whose parent is not in
    the list (the root, or a child of a span that was not exported) starts at depth 0."""
    ids = {span.span_id for span in spans}
    children: dict[str | None, list[Span]] = {}
    for span in spans:
        parent = span.parent_id if span.parent_id in ids else None
        children.setdefault(parent, []).append(span)
    lines: list[TreeLine] = []

    def walk(parent: str | None, depth: int) -> None:
        for span in sorted(children.get(parent, []), key=lambda item: item.start):
            lines.append(TreeLine(depth, span.name, span.kind, round(span.ms, 1)))
            walk(span.span_id, depth + 1)

    walk(None, 0)
    return lines


def format_tree(lines: list[TreeLine]) -> str:
    return "\n".join(f"{'  ' * line.depth}{line.name} ({line.kind}) {line.ms:.1f} ms" for line in lines)


def fetch_traces(url: str, project: str) -> dict[str, list[Span]]:
    """Read every span of a Phoenix project, grouped by trace id, oldest trace first."""
    from phoenix.client import Client

    frame = Client(base_url=url).spans.get_spans_dataframe(project_identifier=project, limit=10000)
    traces: dict[str, list[Span]] = {}
    for _, row in frame.sort_values("start_time").iterrows():
        parent = row["parent_id"]
        traces.setdefault(row["context.trace_id"], []).append(Span(
            span_id=row["context.span_id"], parent_id=parent if isinstance(parent, str) else None,
            name=row["name"], kind=str(row.get("span_kind")),
            start=row["start_time"].timestamp(), end=row["end_time"].timestamp()))
    return traces
