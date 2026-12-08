"""Exercise 05: the server's deployment settings, health route, auth, Host check, and JSON logs,
plus the Compose file and pins. No Docker, no Ollama: the search is fake."""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import re
import sys
from pathlib import Path

import pytest
import yaml
from starlette.testclient import TestClient

MODULE_6 = Path(__file__).resolve().parents[1]
FOLDER = MODULE_6 / "05-deploying-the-server"
spec = importlib.util.spec_from_file_location("deploy_server", FOLDER / "server.py")
assert spec is not None and spec.loader is not None
server_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = server_module
spec.loader.exec_module(server_module)

from rag.data import load_corpus  # noqa: E402

CORPUS = load_corpus()
TOKEN = "test-token"


def settings(**overrides):
    return server_module.settings_from_env({"SERVER_VERSION": "9.9.9", **overrides})


def make_client(ollama_up: bool):
    async def check_ollama(url: str) -> bool:
        return ollama_up

    server = server_module.build_server(lambda query: CORPUS[:4], CORPUS, settings(AUTH_TOKEN=TOKEN), check_ollama)
    return TestClient(server.streamable_http_app(), base_url="http://127.0.0.1:8765")


@pytest.fixture
def client():
    with make_client(ollama_up=True) as test_client:
        yield test_client
    logging.getLogger().handlers[:] = []


# ---------------------------------------------------------------- settings


def test_settings_defaults_for_a_container():
    assert server_module.settings_from_env({"AUTH_TOKEN": "t"}) == {
        "transport": "streamable-http", "host": "0.0.0.0", "port": 8765, "token": "t", "log_level": "INFO",
        "version": "dev", "search_results": 4, "shutdown_seconds": 10, "ollama_url": "http://localhost:11434"}


def test_http_without_a_token_refuses_to_start_but_stdio_needs_none():
    for env in ({}, {"AUTH_TOKEN": ""}):
        with pytest.raises(ValueError, match="AUTH_TOKEN is required over streamable-http"):
            server_module.settings_from_env(env)
    assert server_module.settings_from_env({"TRANSPORT": "stdio"})["token"] is None


def test_settings_reject_a_bad_transport_or_log_level():
    with pytest.raises(ValueError, match=r"TRANSPORT must be one of \('streamable-http', 'stdio'\), not 'sse'"):
        server_module.settings_from_env({"TRANSPORT": "sse", "AUTH_TOKEN": "t"})
    with pytest.raises(ValueError, match="LOG_LEVEL must be one of"):
        server_module.settings_from_env({"LOG_LEVEL": "LOUD", "AUTH_TOKEN": "t"})


# ---------------------------------------------------------------- the running app


def test_health_answers_without_a_token(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "9.9.9", "chunks": len(CORPUS), "ollama": "ok"}


def test_health_is_503_when_ollama_is_unreachable():
    with make_client(ollama_up=False) as test_client:
        response = test_client.get("/health")
    logging.getLogger().handlers[:] = []
    assert response.status_code == 503
    assert response.json()["status"] == "degraded" and response.json()["ollama"] == "unreachable"


def test_ollama_reachable_is_false_when_nothing_listens():
    import asyncio

    assert asyncio.run(server_module.ollama_reachable("http://127.0.0.1:9")) is False


def test_mcp_needs_the_token(client):
    response = client.post("/mcp", json={}, headers={"Accept": "application/json, text/event-stream"})
    assert response.status_code == 401


def test_mcp_rejects_a_foreign_host_header(client):
    headers = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json, text/event-stream",
               "Host": "attacker.example"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    assert client.post("/mcp", json=request, headers=headers).status_code == 421
    headers["Host"] = "127.0.0.1:8765"
    assert client.post("/mcp", json=request, headers=headers).status_code == 200


# ---------------------------------------------------------------- logs


def test_every_log_line_is_json_with_time_level_logger_and_message():
    stream = io.StringIO()
    server_module.configure_json_logging("INFO", stream)
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 1)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        logging.getLogger("course_server.deploy").exception("search failed")
    logging.getLogger("uvicorn.access").debug("below the level")
    logging.getLogger().handlers[:] = []
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [(line["level"], line["logger"], line["message"]) for line in lines] == [
        ("INFO", "uvicorn.error", "Started server process [1]"), ("ERROR", "course_server.deploy", "search failed")]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", lines[0]["time"])
    assert "RuntimeError: boom" in lines[1]["exception"]


# ---------------------------------------------------------------- Compose and the image


def test_compose_publishes_the_server_on_loopback_only_and_waits_for_the_model():
    services = yaml.safe_load((FOLDER / "compose.yaml").read_text(encoding="utf-8"))["services"]
    assert services["server"]["ports"] == ["127.0.0.1:8765:8765"]
    assert all("ports" not in service for name, service in services.items() if name != "server")
    assert services["server"]["depends_on"] == {"ollama-pull": {"condition": "service_completed_successfully"}}
    assert services["server"]["restart"] == services["ollama"]["restart"] == "unless-stopped"
    assert services["server"]["environment"]["AUTH_TOKEN"].startswith("${AUTH_TOKEN:?")
    assert services["ollama-pull"]["entrypoint"] == ["ollama", "pull", "nomic-embed-text"]


def test_dockerfile_runs_as_a_non_root_user_with_a_health_check():
    dockerfile = (FOLDER / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER server\n" in dockerfile
    assert 'HEALTHCHECK' in dockerfile and 'CMD ["python", "server.py"]' in dockerfile


def test_image_pins_match_the_lock_file():
    lock = (MODULE_6.parent / "uv.lock").read_text(encoding="utf-8")
    locked = dict(re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', lock))
    pins = [line.split("==") for line in (FOLDER / "requirements.txt").read_text().splitlines()
            if line and not line.startswith("#")]
    assert pins and all(locked[name] == version for name, version in pins), pins
