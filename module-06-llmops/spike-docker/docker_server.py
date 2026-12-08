"""Entry point for Module 5's course server in a container (Module 6 spike).

Inside a container, 127.0.0.1 is the container's own loopback: a server bound there cannot be
reached through a published port. `HOST` sets the bind address; Compose publishes the port on
the host's 127.0.0.1 only.
"""

import os
import sys

sys.path.insert(0, "/app/module-05-mcp")
import course_server  # noqa: E402
from rag.data import load_corpus  # noqa: E402

course_server.HOST = os.getenv("HOST", "0.0.0.0")
server = course_server.create_server(
    course_server.chroma_search(),
    load_corpus(),
    port=int(os.getenv("PORT", "8765")),
    log_level=os.getenv("LOG_LEVEL", "INFO"),
    token=os.getenv("AUTH_TOKEN") or None,
)
server.run(transport="streamable-http")
