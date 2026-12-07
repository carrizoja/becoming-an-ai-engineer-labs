"""Module 5's course server over stdio, traced: its search is a `retrieve` span in the client's trace.

Started by the Module 6 exercises as the MCP server process; not meant to be run by hand.
`PHOENIX_PROJECT` and `PHOENIX_ENDPOINT` say where to send the spans. Needs Ollama.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("LITELLM_LOG", "ERROR")

import tracing  # noqa: E402

provider = tracing.register_tracing(os.environ["PHOENIX_PROJECT"], os.getenv("PHOENIX_ENDPOINT"))
tracing.use_instrumented_stdio()

import bootstrap  # noqa: E402
from opentelemetry import trace  # noqa: E402
from rag.data import load_corpus  # noqa: E402

course_server = bootstrap.load_course_server()
search = course_server.chroma_search()
tracer = trace.get_tracer("course-server")


def traced_search(query: str):
    with tracer.start_as_current_span("retrieve", attributes={"openinference.span.kind": "RETRIEVER",
                                                              "input.value": query}) as span:
        chunks = search(query)
        span.set_attribute("output.value", ", ".join(chunk.id for chunk in chunks))
        return chunks


try:
    course_server.create_server(traced_search, load_corpus(), log_level="WARNING").run(transport="stdio")
finally:
    provider.force_flush()
