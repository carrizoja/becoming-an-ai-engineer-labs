"""Helpers of the remote MCP exercise: reachability, source headers, and the shared prompt."""

from __future__ import annotations

import importlib.util
import json
import signal
import socket
import subprocess
import sys
from pathlib import Path

MODULE_5 = Path(__file__).parents[1]
EXERCISE = MODULE_5 / "04-remote-mcp"
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

spec = importlib.util.spec_from_file_location("remote_mcp", EXERCISE / "remote_mcp.py")
assert spec is not None and spec.loader is not None
remote_mcp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = remote_mcp
spec.loader.exec_module(remote_mcp)


def test_reachable_is_true_for_a_listening_port_and_false_once_closed():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    assert remote_mcp.reachable("127.0.0.1", port)
    listener.close()
    assert not remote_mcp.reachable("127.0.0.1", port)


def test_source_headers_keeps_only_numbered_source_lines():
    text = "[1] (Tokens > What is a token)\nA token is...\n\n[2] (Sampling > Temperature)\nLower is...\n[note] not a source"

    assert remote_mcp.source_headers(text) == ["[1] (Tokens > What is a token)", "[2] (Sampling > Temperature)"]


def test_typescript_client_uses_module_4_system_prompt_verbatim():
    module4, _ = remote_mcp.bootstrap.load_module4()
    source = (EXERCISE / "remote_mcp.ts").read_text(encoding="utf-8")

    assert json.dumps(module4.SYSTEM_PROMPT) in source
    assert f"isStepCount({module4.MAX_STEPS})" in source


def test_answer_text_keeps_every_line_of_a_multi_line_answer():
    lines = ["Tool call: search_course({})", "Model calls: 2", "Answer: First line [1].", "", "Second line [2]."]

    assert remote_mcp.answer_text(lines) == "First line [1].\n\nSecond line [2]."
    assert remote_mcp.answer_text(["Model calls: 1"]) == ""


def test_stop_kills_a_server_that_ignores_terminate():
    ignores_sigterm = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    server = subprocess.Popen([sys.executable, "-c", ignores_sigterm], stdout=subprocess.PIPE, text=True)
    assert server.stdout is not None and server.stdout.readline() == "ready\n"

    remote_mcp.stop(server, timeout=0.5)

    assert server.returncode == -signal.SIGKILL


def test_stop_leaves_a_server_that_exits_on_terminate_with_sigterm():
    server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])

    remote_mcp.stop(server)

    assert server.returncode == -signal.SIGTERM


def test_retrieved_sources_ignores_source_like_lines_in_the_answer():
    lines = [
        "Tool call: search_course({})",
        "  [1] (Tokens > What is a token)",
        "Model calls: 2",
        "Answer: See below.",
        "[2] (Sampling > Temperature)",
    ]

    assert remote_mcp.retrieved_sources(lines) == ["[1] (Tokens > What is a token)"]
