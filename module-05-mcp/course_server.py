"""An MCP server that exposes Module 2's retriever and lessons.

It offers the three MCP primitives:
- tool `search_course`: the top 4 chunks for a query, as numbered sources;
- resources: `lesson://index` lists the lessons, and `lesson://{slug}` holds one lesson's text;
- prompt `cite_sources`: Module 2's numbered-sources answering instructions.

Run over stdio (the default) or Streamable HTTP:
    uv run module-05-mcp/course_server.py
    TRANSPORT=streamable-http PORT=8765 uv run module-05-mcp/course_server.py

The server logs each request to stderr at INFO; set LOG_LEVEL=WARNING to keep it quiet.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path

# Over stdio, stdout carries JSON-RPC messages only. LiteLLM logs every embedding call to
# stdout at INFO level, which corrupts the stream, so keep it to errors.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parent
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import anyio
import bootstrap  # noqa: F401
from mcp.server.fastmcp import FastMCP
from rag.data import Chunk, load_corpus
from rag.pipeline import INSTRUCTIONS

K_TOOL = 4
HOST = "127.0.0.1"


class SessionEndNoise(logging.Filter):
    """Drop one misleading error that `mcp` 1.30 logs when a client ends its session properly.

    The Python client keeps a GET stream open for server-initiated messages and, on close, sends
    DELETE. The server's `terminate()` then closes that stream's channels while its writer task is
    still reading them, and the task logs `ClosedResourceError` at ERROR level with a traceback.
    The session has ended as asked; nothing failed. Any other error, from this task or elsewhere,
    is still logged.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        error = record.exc_info[1] if record.exc_info else None
        return not (record.msg == "Error in standalone SSE writer" and isinstance(error, anyio.ClosedResourceError))


logging.getLogger("mcp.server.streamable_http").addFilter(SessionEndNoise())

Search = Callable[[str], list[Chunk]]


def format_results(chunks: list[Chunk]) -> str:
    """Number the chunks from 1, as Module 4's tool does for a question's first search."""
    return "\n\n".join(
        f"[{number}] ({chunk.lesson_title} > {chunk.heading})\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )


def lesson_text(corpus: list[Chunk], slug: str) -> str:
    """Join a lesson's chunks under their headings. Chunks overlap, so text can repeat."""
    chunks = [chunk for chunk in corpus if chunk.lesson == slug]
    if not chunks:
        raise ValueError(f"Unknown lesson: {slug}")
    parts = [f"# {chunks[0].lesson_title}"]
    heading = None
    for chunk in chunks:
        if chunk.heading != heading:
            heading = chunk.heading
            parts.append(f"## {heading}")
        parts.append(chunk.text)
    return "\n\n".join(parts)


def lesson_index(corpus: list[Chunk]) -> str:
    """One line per lesson, `slug: title`, in corpus order."""
    titles = {chunk.lesson: chunk.lesson_title for chunk in corpus}
    return "\n".join(f"{slug}: {title}" for slug, title in titles.items())


def create_server(search: Search, corpus: list[Chunk], port: int = 8765, log_level: str = "INFO") -> FastMCP:
    """Build the server around any search function, so tests can pass one without Ollama."""
    mcp = FastMCP("course", host=HOST, port=port, log_level=log_level)

    @mcp.tool()
    def search_course(query: str) -> str:
        """Search course lessons using a focused semantic query."""
        return format_results(search(query))

    @mcp.resource("lesson://index", mime_type="text/plain")
    def lessons() -> str:
        """The course lessons a client can read, one `slug: title` per line."""
        return lesson_index(corpus)

    @mcp.resource("lesson://{slug}", mime_type="text/markdown")
    def lesson(slug: str) -> str:
        """The full text of one course lesson."""
        return lesson_text(corpus, slug)

    @mcp.prompt()
    def cite_sources(question: str, sources: str) -> str:
        """Answer a question from numbered sources, citing them like [2]."""
        return f"Sources:\n\n{sources}\n\nQuestion: {question}\n\n{INSTRUCTIONS}"

    return mcp


def chroma_search(collection: str = "module_05_server") -> Search:
    """Index the corpus in Chroma with Module 2's pipeline and search it. Needs Ollama."""
    from rag.adapters.chroma_store import ChromaStore
    from rag.pipeline import index, retrieve

    store = ChromaStore(collection=collection)
    index(store, load_corpus())
    return lambda query: [chunk for chunk, _ in retrieve(store, query, K_TOOL)]


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

if __name__ == "__main__":
    # Check settings before indexing, which takes about 10 s.
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    if log_level not in LOG_LEVELS:
        raise SystemExit(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}, not {log_level!r}")
    port = int(os.getenv("PORT", "8765"))
    server = create_server(chroma_search(), load_corpus(), port=port, log_level=log_level)
    server.run(transport=os.getenv("TRANSPORT", "stdio"))
