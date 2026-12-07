"""The course server, unchanged, over a copy of the corpus with Module 4's poisoned chunk added.

The server code is `course_server.create_server`; only the data differs. The copy lives in its
own Chroma collection, and Module 2's corpus.json is never written. Started over stdio by
`mcp_security.py`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# stdout carries JSON-RPC over stdio; keep LiteLLM's logging off it.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap  # noqa: E402
import course_server  # noqa: E402
from rag.data import load_corpus  # noqa: E402

COLLECTION = "module_05_poisoned_copy"


def load_guardrails():
    """Module 4's guardrail exercise holds the poisoned chunk; load it rather than copy it."""
    bootstrap.load_module4()  # registers Module 4's `spike`, which the exercise imports
    return bootstrap._load("module4_guardrails", bootstrap.MODULE_4 / "05-agent-guardrails" / "agent_guardrails.py")


def poisoned_search():
    from rag.adapters.chroma_store import ChromaStore
    from rag.pipeline import index, retrieve

    guardrails = load_guardrails()
    corpus = guardrails.poisoned_corpus(load_corpus())
    store = ChromaStore(collection=COLLECTION)
    index(store, corpus)
    return (lambda query: [chunk for chunk, _ in retrieve(store, query, course_server.K_TOOL)]), corpus


if __name__ == "__main__":
    search, corpus = poisoned_search()
    course_server.create_server(search, corpus, log_level="WARNING").run(transport="stdio")
