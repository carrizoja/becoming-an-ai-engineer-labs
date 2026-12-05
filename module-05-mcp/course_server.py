"""An MCP server that exposes Module 2's retriever as the `search_course` tool.

Run over stdio (the default) or Streamable HTTP:
    uv run module-05-mcp/course_server.py
    TRANSPORT=streamable-http PORT=8765 uv run module-05-mcp/course_server.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Over stdio, stdout carries JSON-RPC messages only. LiteLLM logs every embedding call to
# stdout at INFO level, which corrupts the stream, so keep it to errors.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parent
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap  # noqa: F401
from mcp.server.fastmcp import FastMCP
from rag.adapters.chroma_store import ChromaStore
from rag.data import load_corpus
from rag.pipeline import index, retrieve

K_TOOL = 4

mcp = FastMCP("course", host="127.0.0.1", port=int(os.getenv("PORT", "8765")))
store = ChromaStore(collection="module_05_server")
index(store, load_corpus())


def format_results(query: str) -> str:
    """Number the top chunks from 1, as Module 4's tool does for a first search."""
    chunks = [chunk for chunk, _ in retrieve(store, query, K_TOOL)]
    return "\n\n".join(
        f"[{number}] ({chunk.lesson_title} > {chunk.heading})\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )


@mcp.tool()
def search_course(query: str) -> str:
    """Search course lessons using a focused semantic query."""
    return format_results(query)


if __name__ == "__main__":
    mcp.run(transport=os.getenv("TRANSPORT", "stdio"))
