"""Run the course server over Streamable HTTP and use it from Python and from TypeScript.

The server code is the same as over stdio; only the transport changes. Here the script starts
the server as an HTTP service on 127.0.0.1, and two clients that share nothing but its URL
answer the same question:
- a Python agent: Module 4's `create_agent` with tools from `MultiServerMCPClient` (`http`);
- a TypeScript script (`remote_mcp.ts`): the AI SDK's MCP client and `generateText`.

The script checks that the server is reachable on 127.0.0.1 and not on this machine's network
address, and that it stops at the end.

Run from the repository root (needs Ollama and Node 22.18+; about 30 s):
    uv run module-05-mcp/04-remote-mcp/remote_mcp.py

Other inputs:
    QUESTION="What is few-shot prompting?" PORT=8766 uv run module-05-mcp/04-remote-mcp/remote_mcp.py
TS_TIMEOUT (seconds, default 300) bounds the TypeScript client's run.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# The adapter and this script share one environment; keep LiteLLM off stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap  # noqa: E402

HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8765"))
QUESTION = os.getenv("QUESTION", "Which temperature should I use when extracting data from text?")
MODEL = os.getenv("MODEL", "llama3.1:8b")
SERVER = MODULE_5 / "course_server.py"
TS_CLIENT = Path(__file__).with_name("remote_mcp.ts")
URL = f"http://{HOST}:{PORT}/mcp"
SOURCE = re.compile(r"^\[\d+\] \(")
TS_TIMEOUT = float(os.getenv("TS_TIMEOUT", "300"))


def reachable(host: str, port: int, timeout: float = 1.0) -> bool:
    with socket.socket() as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def network_address() -> str | None:
    """This machine's address on its network. Connecting a UDP socket sends no packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # TEST-NET-1: never routed, only used to pick an interface
            address = sock.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") else address


def wait_for_port(port: int, server: subprocess.Popen, timeout: float = 120) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"The server exited with code {server.returncode} before listening")
        if reachable(HOST, port):
            return time.perf_counter() - started
        time.sleep(0.2)
    raise TimeoutError(f"The server did not listen on port {port} within {timeout:.0f} s")


def source_headers(text: str) -> list[str]:
    return [line for line in text.splitlines() if SOURCE.match(line)]


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))


async def python_agent() -> list[str]:
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_ollama import ChatOllama

    module4, _ = bootstrap.load_module4()
    client = MultiServerMCPClient({"course": {"transport": "http", "url": URL}})
    # Over HTTP the adapter's default tools are cheap: each call opens a session on a running
    # server instead of starting a new process, as it does over stdio.
    tools = await client.get_tools()
    print(f"Connected to {URL}; tools: {', '.join(tool.name for tool in tools)}")
    print(f"Model: ollama:{MODEL}")
    search = next(tool for tool in tools if tool.name == "search_course")
    started = time.perf_counter()
    await search.ainvoke({"query": QUESTION})
    print(f"One call with the default tools (new HTTP session): {time.perf_counter() - started:.2f} s")

    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
    agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": QUESTION}]},
        config={"recursion_limit": module4.MAX_STEPS * 2 + 1},
    )
    lines: list[str] = []
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                lines.append(f"Tool call: {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
        elif isinstance(message, ToolMessage):
            lines.extend(f"  {header}" for header in source_headers(message_text(message.content)))
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    lines.append(f"Model calls: {len(ai_messages)}")
    lines.append(f"Answer: {str(ai_messages[-1].content).strip()}")
    print("\n".join(lines))
    # One line per printed line, the same shape as the TypeScript client's captured stdout.
    return "\n".join(lines).splitlines()


def typescript_client() -> list[str]:
    env = {**os.environ, "MCP_URL": URL, "QUESTION": QUESTION, "MODEL": f"ollama:{MODEL}"}
    try:
        completed = subprocess.run(
            ["node", str(TS_CLIENT)],
            env=env,
            capture_output=True,
            text=True,
            cwd=bootstrap.REPOSITORY_ROOT,
            timeout=TS_TIMEOUT,  # run() kills the child when the timeout expires
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"remote_mcp.ts did not finish within {TS_TIMEOUT:.0f} s") from error
    print(completed.stdout.rstrip())
    if completed.returncode != 0:
        raise RuntimeError(f"remote_mcp.ts exited with code {completed.returncode}:\n{completed.stderr}")
    return completed.stdout.splitlines()


def answer_text(lines: list[str]) -> str:
    """The answer, from its "Answer: " line to the end of the output; answers can span lines."""
    for index, line in enumerate(lines):
        if line.startswith("Answer: "):
            return "\n".join([line[len("Answer: ") :], *lines[index + 1 :]]).strip()
    return ""


def stop(server: subprocess.Popen, timeout: float = 10) -> None:
    """Ask the server to stop; kill it if it is still running after `timeout` seconds."""
    server.terminate()
    try:
        server.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def retrieved_sources(lines: list[str]) -> list[str]:
    """Source headers printed before the answer; an answer can quote a header too."""
    before_answer = []
    for line in lines:
        if line.startswith("Answer: "):
            break
        before_answer.append(line.strip())
    return [line for line in before_answer if SOURCE.match(line)]


def compare(python_lines: list[str], ts_lines: list[str]) -> None:
    print("\n4. Same question, same server, two languages")
    print(f"   searches: Python {sum(l.startswith('Tool call:') for l in python_lines)}, "
          f"TypeScript {sum(l.startswith('Tool call:') for l in ts_lines)}")
    print(f"   same sources: {retrieved_sources(python_lines) == retrieved_sources(ts_lines)}")
    print(f"   same answer text: {answer_text(python_lines) == answer_text(ts_lines)}")


def main() -> int:
    env = {**os.environ, "TRANSPORT": "streamable-http", "PORT": str(PORT), "LOG_LEVEL": "WARNING"}
    if reachable(HOST, PORT):
        raise SystemExit(f"Port {PORT} is already in use; set PORT to a free one")
    server = subprocess.Popen([sys.executable, str(SERVER)], env=env)
    try:
        print(f"1. Server: {SERVER.relative_to(bootstrap.REPOSITORY_ROOT)} over Streamable HTTP")
        startup = wait_for_port(PORT, server)
        print(f"   listening after {startup:.1f} s at {URL}")
        address = network_address()
        print(f"   reachable on {HOST}:{PORT}: {reachable(HOST, PORT)}")
        if address:
            print(f"   reachable on this machine's network address {address}:{PORT}: {reachable(address, PORT)}")
        else:
            print("   no network address to test (no non-loopback interface)")

        print(f"\nQuestion: {QUESTION}")
        print("\n2. Python agent (langchain-mcp-adapters, http transport)")
        python_lines = asyncio.run(python_agent())
        print("\n3. TypeScript client (AI SDK MCP client)")
        ts_lines = typescript_client()
        compare(python_lines, ts_lines)
    finally:
        stop(server)
    print(f"\n5. Server stopped (exit code {server.returncode}); "
          f"reachable on {HOST}:{PORT}: {reachable(HOST, PORT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
