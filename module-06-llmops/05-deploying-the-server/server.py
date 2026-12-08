"""Module 5's course server, ready to run in a container.

What deployment adds around Module 5's `create_server`, without changing it:
- configuration from environment variables: `TRANSPORT`, `HOST`, `PORT`, `AUTH_TOKEN`,
  `LOG_LEVEL`, `SERVER_VERSION`, and `SEARCH_RESULTS` (sources per search);
- `GET /health`, which needs no token, for Docker's health check: 200 when Ollama, which embeds
  every query, answers, and 503 when it does not;
- a required `AUTH_TOKEN` over HTTP: without one the server refuses to start;
- logs as one JSON object per line on stdout, including uvicorn's;
- graceful shutdown: on SIGTERM, uvicorn stops accepting connections and lets requests in
  flight finish, for up to `SHUTDOWN_SECONDS`.

Inside a container the server binds 0.0.0.0, because the container's own 127.0.0.1 cannot be
reached through a published port. Compose publishes the port on the host's 127.0.0.1 only, and
the server still accepts only `Host: 127.0.0.1` or `localhost` headers (DNS-rebinding protection).

Started by the Dockerfile; to run it on the host instead (needs Ollama):
    HOST=127.0.0.1 uv run module-06-llmops/05-deploying-the-server/server.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
# In the image, Module 5 sits next to this file; in the repository, one folder up.
MODULE_5 = HERE / "module-05-mcp" if (HERE / "module-05-mcp").is_dir() else HERE.parent.parent / "module-05-mcp"
sys.path.insert(0, str(MODULE_5))

os.environ.setdefault("LITELLM_LOG", "ERROR")

TRANSPORTS = ("streamable-http", "stdio")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class JsonFormatter(logging.Formatter):
    """One JSON object per record: time (UTC), level, logger, message, and the exception if any."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_json_logging(level: str, stream=None) -> None:
    """Send every logger's records, uvicorn's and the MCP SDK's included, to one JSON handler."""
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "mcp", "FastMCP"):
        logger = logging.getLogger(name)
        logger.handlers[:] = []
        logger.propagate = True


def settings_from_env(env: dict[str, str]) -> dict:
    """Read and check the configuration; a bad value stops the server before it indexes."""
    transport = env.get("TRANSPORT", "streamable-http")
    if transport not in TRANSPORTS:
        raise ValueError(f"TRANSPORT must be one of {TRANSPORTS}, not {transport!r}")
    level = env.get("LOG_LEVEL", "INFO").upper()
    if level not in LOG_LEVELS:
        raise ValueError(f"LOG_LEVEL must be one of {LOG_LEVELS}, not {level!r}")
    settings = {
        "transport": transport,
        "host": env.get("HOST", "0.0.0.0"),
        "port": int(env.get("PORT", "8765")),
        "token": env.get("AUTH_TOKEN") or None,
        "log_level": level,
        "version": env.get("SERVER_VERSION", "dev"),
        "search_results": int(env.get("SEARCH_RESULTS", "4")),
        "shutdown_seconds": int(env.get("SHUTDOWN_SECONDS", "10")),
        "ollama_url": env.get("OLLAMA_URL", "http://localhost:11434"),
    }
    if settings["transport"] == "streamable-http" and not settings["token"]:
        raise ValueError("AUTH_TOKEN is required over streamable-http: without it any local process can call the tools")
    return settings


async def ollama_reachable(url: str) -> bool:
    import httpx

    try:
        async with httpx.AsyncClient(timeout=2) as client:
            return (await client.get(f"{url}/api/version")).status_code == 200
    except httpx.HTTPError:
        return False


def build_server(search, corpus, settings: dict, check_ollama=ollama_reachable):
    """Module 5's server plus the health route and the allowed Host headers."""
    import course_server
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    course_server.HOST = settings["host"]
    course_server.K_TOOL = settings["search_results"]
    server = course_server.create_server(search, corpus, port=settings["port"],
                                         log_level=settings["log_level"], token=settings["token"])
    server.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*"],
        allowed_origins=["http://127.0.0.1", "http://127.0.0.1:*", "http://localhost", "http://localhost:*"],
    )

    @server.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        ollama = await check_ollama(settings["ollama_url"])
        body = {"status": "ok" if ollama else "degraded", "version": settings["version"], "chunks": len(corpus),
                "ollama": "ok" if ollama else "unreachable"}
        return JSONResponse(body, status_code=200 if ollama else 503)

    return server


def main() -> int:
    settings = settings_from_env(dict(os.environ))
    configure_json_logging(settings["log_level"])
    log = logging.getLogger("course_server.deploy")
    log.info(json.dumps({key: value for key, value in settings.items() if key != "token"} | {"auth": bool(settings["token"])}))

    import course_server
    from rag.data import load_corpus

    corpus = load_corpus()
    server = build_server(course_server.chroma_search(), corpus, settings)
    configure_json_logging(settings["log_level"])  # FastMCP installs its own handler on creation
    log.info("indexed %d chunks; serving version %s", len(corpus), settings["version"])
    if settings["transport"] == "stdio":
        server.run(transport="stdio")
        return 0

    import uvicorn

    config = uvicorn.Config(server.streamable_http_app(), host=settings["host"], port=settings["port"],
                            log_config=None, timeout_graceful_shutdown=settings["shutdown_seconds"])
    uvicorn.Server(config).run()
    log.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
