"""Deploy the course server with Docker Compose, catch a bad release, and roll it back.

The script:
1. builds two image tags: 1.0.0, and 1.1.0, a release with a bad default (`SEARCH_RESULTS=0`, so
   every search returns no sources) that still starts and passes its health check;
2. deploys 1.0.0 next to Ollama (CPU, embeddings only), waits for Docker's health check, and
   runs a smoke test: an MCP client over Streamable HTTP, with a bearer token, calls
   `search_course` and expects numbered sources;
3. checks the port is published on 127.0.0.1 only, and that the host's network address refuses it;
4. reads the server's logs and checks every line is JSON;
5. deploys 1.1.0: healthy, but the smoke test fails, so it rolls back to 1.0.0 and smoke-tests again;
6. stops the server with SIGTERM and records how long the graceful shutdown took and its exit code;
7. always removes the containers and the network at the end. The images and the Ollama model
   volume stay, so the next run starts faster; `CLEAN=1` removes the volume too.

Run from the repository root (needs Docker and about 6.5 GB of disk: on disk, Ollama's image
takes 5.1 GB, the server image 892 MB, and the embedding model 274 MB; the first run downloads
them, and later runs take under a minute):
    uv run module-06-llmops/05-deploying-the-server/deploy.py
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[1]
COMPOSE_FILE = HERE / "compose.yaml"
DOCKERFILE = HERE / "Dockerfile"
PROJECT = "module-06-server"
URL = "http://127.0.0.1:8765"
RESULTS_PATH = HERE / "results.json"
RELEASES = {"1.0.0": {"SEARCH_RESULTS": "4"}, "1.1.0": {"SEARCH_RESULTS": "0"}}


def run(command: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=REPOSITORY_ROOT, env=env, check=check, capture_output=True, text=True)


def compose(*args: str, tag: str, token: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "SERVER_TAG": tag, "AUTH_TOKEN": token}
    return run(["docker", "compose", "-p", PROJECT, "-f", str(COMPOSE_FILE), *args], env=env, check=check)


def server_container() -> str:
    output = run(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}",
                  "--filter", "label=com.docker.compose.service=server"]).stdout.split()
    if len(output) != 1:
        raise RuntimeError(f"expected one server container, found {len(output)}")
    return output[0]


def inspect(container: str, template: str) -> str:
    return run(["docker", "inspect", "--format", template, container]).stdout.strip()


def build(tag: str, args: dict[str, str]) -> dict[str, Any]:
    started = time.perf_counter()
    build_args = [item for key, value in {"SERVER_VERSION": tag, **args}.items() for item in ("--build-arg", f"{key}={value}")]
    run(["docker", "build", "-q", "-f", str(DOCKERFILE), *build_args, "-t", f"course-server:{tag}", "."])
    size = run(["docker", "image", "inspect", f"course-server:{tag}", "--format", "{{.Size}}"]).stdout.strip()
    return {"tag": tag, "seconds": round(time.perf_counter() - started, 1), "size_mb": round(int(size) / 1e6)}


def wait_healthy(timeout: float = 600) -> float:
    """Seconds until Docker reports the server container healthy. The first run waits for the
    Ollama image and the embedding model to download."""
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        try:
            status = inspect(server_container(), "{{.State.Health.Status}}")
        except (RuntimeError, subprocess.CalledProcessError):
            status = "starting"
        if status == "healthy":
            return round(time.perf_counter() - started, 1)
        if status == "unhealthy":
            raise RuntimeError("the server container is unhealthy")
        time.sleep(1)
    raise RuntimeError(f"the server was not healthy within {timeout:.0f} s")


def deploy(tag: str, token: str) -> dict[str, Any]:
    """Start or replace the server with `tag`, leaving Ollama running."""
    started = time.perf_counter()
    compose("up", "-d", "--no-deps", "server", tag=tag, token=token)
    healthy_after = wait_healthy()
    with urllib.request.urlopen(f"{URL}/health", timeout=5) as response:
        health = json.loads(response.read())
    return {"tag": tag, "healthy_after_seconds": healthy_after, "health": health,
            "deploy_seconds": round(time.perf_counter() - started, 1)}


def smoke_test(token: str, query: str = "What is a token?") -> dict[str, Any]:
    """What a client would do: connect over Streamable HTTP, list tools, and search. Passes when the
    search returns at least one numbered source."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async def check() -> dict[str, Any]:
        async with streamablehttp_client(f"{URL}/mcp", headers={"Authorization": f"Bearer {token}"}) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = [tool.name for tool in (await session.list_tools()).tools]
                started = time.perf_counter()
                result = await session.call_tool("search_course", {"query": query})
                text = "".join(getattr(block, "text", "") for block in result.content)
                return {"tools": tools, "call_ms": round((time.perf_counter() - started) * 1000, 1),
                        "sources": text.count("\n[") + text.startswith("["), "passed": "[1]" in text,
                        "result_start": text[:80]}

    return asyncio.run(check())


def unauthorized_status() -> int:
    request = urllib.request.Request(f"{URL}/mcp", method="POST", data=b"{}",
                                     headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def host_address() -> str | None:
    """This machine's address on its network (no packet is sent), or None when it has none."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # a documentation address; connect() only picks a route
            address = probe.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") else address


def reachable(host: str, port: int = 8765) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def published_ports(container: str) -> list[str]:
    ports = json.loads(inspect(container, "{{json .NetworkSettings.Ports}}"))
    return [f"{binding['HostIp']}:{binding['HostPort']}" for bindings in ports.values() if bindings for binding in bindings]


def json_log_lines(container: str) -> dict[str, Any]:
    output = run(["docker", "logs", container]).stdout.splitlines()
    parsed, other = [], []
    for line in output:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            other.append(line)
    return {"lines": len(output), "json": len(parsed), "not_json": other[:5], "sample": parsed[:3]}


def graceful_stop(container: str) -> dict[str, Any]:
    started = time.perf_counter()
    run(["docker", "stop", "--time", "15", container])
    logs = run(["docker", "logs", "--tail", "5", container]).stdout.splitlines()
    return {"seconds": round(time.perf_counter() - started, 1), "exit_code": int(inspect(container, "{{.State.ExitCode}}")),
            "last_messages": [json.loads(line).get("message") for line in logs if line.startswith("{")]}


def remaining_containers() -> int:
    """Containers of this project still present; -1 when Docker cannot be asked."""
    listed = run(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}"], check=False)
    return len(listed.stdout.split()) if listed.returncode == 0 else -1


def main() -> int:
    if reachable("127.0.0.1"):
        print("Port 8765 is already in use on 127.0.0.1; stop whatever holds it first.")
        return 1
    token = secrets.token_urlsafe(32)  # passed to the container as AUTH_TOKEN, never written to disk
    results: dict[str, Any] = {}
    completed = False
    try:
        print("1. Building course-server:1.0.0 and :1.1.0", flush=True)
        results["builds"] = [build(tag, args) for tag, args in RELEASES.items()]
        for item in results["builds"]:
            print(f"   {item['tag']}: {item['seconds']} s, {item['size_mb']} MB")

        print("2. Deploying 1.0.0 (starts Ollama and pulls the embedding model on the first run)", flush=True)
        compose("up", "-d", tag="1.0.0", token=token)
        results["deploy_1_0_0"] = first = deploy("1.0.0", token)
        first["smoke"] = smoke_test(token)
        first["unauthorized_status"] = unauthorized_status()
        print(f"   healthy after {first['healthy_after_seconds']} s: {first['health']}")
        print(f"   smoke test {'passed' if first['smoke']['passed'] else 'FAILED'}: tools {first['smoke']['tools']}, "
              f"{first['smoke']['sources']} sources in {first['smoke']['call_ms']} ms")
        print(f"   without the token: HTTP {first['unauthorized_status']}")
        if not first["smoke"]["passed"] or first["unauthorized_status"] != 401:
            raise RuntimeError("release 1.0.0 failed its checks")

        print("3. Where the port is published", flush=True)
        address = host_address()
        # The address itself is printed but not saved: results.json is committed.
        exposure = results["exposure"] = {
            "published": published_ports(server_container()),
            "loopback_reachable": reachable("127.0.0.1"),
            "host_address_found": address is not None,
            "host_address_reachable": reachable(address) if address else None,
        }
        print(f"   published on {exposure['published']}; 127.0.0.1 reachable: {exposure['loopback_reachable']}; "
              f"{address} reachable: {exposure['host_address_reachable']}")
        if exposure["published"] != ["127.0.0.1:8765"] or exposure["host_address_reachable"]:
            raise RuntimeError("the server is reachable beyond 127.0.0.1")

        print("4. Logs", flush=True)
        logs = results["logs"] = json_log_lines(server_container())
        print(f"   {logs['json']} of {logs['lines']} lines are JSON; first: {json.dumps(logs['sample'][0])}")
        if logs["not_json"]:
            raise RuntimeError(f"log lines that are not JSON: {logs['not_json']}")

        print("5. Deploying 1.1.0, then rolling back", flush=True)
        second = results["deploy_1_1_0"] = deploy("1.1.0", token)
        second["smoke"] = smoke_test(token)
        print(f"   healthy after {second['healthy_after_seconds']} s: {second['health']}")
        print(f"   smoke test {'passed' if second['smoke']['passed'] else 'FAILED'}: {second['smoke']['sources']} sources, "
              f"result starts {second['smoke']['result_start']!r}")
        if second["smoke"]["passed"]:
            raise RuntimeError("release 1.1.0 was expected to fail its smoke test")
        rollback = results["rollback"] = deploy("1.0.0", token)
        rollback["smoke"] = smoke_test(token)
        print(f"   rolled back to {rollback['health']['version']} in {rollback['deploy_seconds']} s; smoke test "
              f"{'passed' if rollback['smoke']['passed'] else 'FAILED'}")
        if not rollback["smoke"]["passed"]:
            raise RuntimeError("the rollback failed its smoke test")

        print("6. Graceful shutdown (SIGTERM)", flush=True)
        stop = results["stop"] = graceful_stop(server_container())
        print(f"   stopped in {stop['seconds']} s with exit code {stop['exit_code']}; last messages {stop['last_messages']}")
        completed = True
    finally:
        compose("down", *(["--volumes"] if os.getenv("CLEAN") == "1" else []), tag="1.0.0", token=token, check=False)
        results["containers_left"] = remaining_containers()
        print(f"7. Removed the containers and the network; containers left: {results['containers_left']}")
    if completed:  # a failed run keeps the last complete results
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {RESULTS_PATH.relative_to(REPOSITORY_ROOT)}")
    return 0 if results["containers_left"] == 0 and results.get("stop", {}).get("exit_code") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
