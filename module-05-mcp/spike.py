"""Check the MCP stack for Module 5 and compare an MCP tool with Module 4's in-process tool.

Run from the repository root:
    uv run module-05-mcp/spike.py

Useful shorter probes:
    MAX_QUESTIONS=2 uv run module-05-mcp/spike.py
    SKIP_ANSWERS=1 uv run module-05-mcp/spike.py
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parent
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from rag.adapters.chroma_store import ChromaStore
from rag.data import Chunk, Question, load_corpus, load_questions
from rag.pipeline import index

module4, module4_langgraph = bootstrap.load_module4()

MODEL = os.getenv("MODEL", "llama3.1:8b")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))
SKIP_ANSWERS = os.getenv("SKIP_ANSWERS", "0") == "1"
HTTP_PORT = int(os.getenv("PORT", "8765"))
SERVER = str(MODULE_5 / "course_server.py")
RESULTS_PATH = MODULE_5 / "spike-results.json"
STDIO = {"course": {"transport": "stdio", "command": sys.executable, "args": [SERVER]}}


def confirm_imports() -> dict[str, str]:
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamablehttp_client
    from mcp.server.fastmcp import FastMCP

    found = [FastMCP, ClientSession, stdio_client, streamablehttp_client, MultiServerMCPClient, load_mcp_tools, create_agent]
    return {item.__name__: f"{item.__module__}.{item.__name__}" for item in found}


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))


def chunks_in(text: str, corpus: list[Chunk]) -> list[Chunk]:
    """Recover chunk ids from a tool result, which shows lesson, heading, and text but no id."""
    found = [(text.find(f"({c.lesson_title} > {c.heading})\n{c.text}"), c) for c in corpus]
    return [chunk for position, chunk in sorted(found, key=lambda pair: pair[0]) if position >= 0]


async def adapter_session_modes() -> dict[str, Any]:
    """The adapter's default tools open a new session, and so start a new stdio server, on every call."""
    client = MultiServerMCPClient(STDIO)
    started = time.perf_counter()
    tools = await client.get_tools()
    listed = time.perf_counter() - started
    per_call = []
    for query in ["what is a token", "temperature"]:
        started = time.perf_counter()
        await tools[0].ainvoke({"query": query})
        per_call.append(round(time.perf_counter() - started, 2))

    async with client.session("course") as session:
        tools = await load_mcp_tools(session)
        persistent = []
        for query in ["what is a token", "temperature"]:
            started = time.perf_counter()
            await tools[0].ainvoke({"query": query})
            persistent.append(round(time.perf_counter() - started, 3))
    return {
        "get_tools_seconds": round(listed, 2),
        "default_tool_call_seconds": per_call,
        "persistent_session_call_seconds": persistent,
    }


def wait_for_port(port: int, timeout: float = 120) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return time.perf_counter() - started
        time.sleep(0.2)
    raise TimeoutError(f"Server did not listen on port {port}")


async def streamable_http_check() -> dict[str, Any]:
    env = {**os.environ, "TRANSPORT": "streamable-http", "PORT": str(HTTP_PORT)}
    server = subprocess.Popen([sys.executable, SERVER], env=env, stderr=subprocess.DEVNULL)
    try:
        startup = wait_for_port(HTTP_PORT)
        client = MultiServerMCPClient({"course": {"transport": "http", "url": f"http://127.0.0.1:{HTTP_PORT}/mcp"}})
        tools = await client.get_tools()
        started = time.perf_counter()
        result = await tools[0].ainvoke({"query": "what is a token"})
        return {
            "server_startup_seconds": round(startup, 2),
            "tools": [tool.name for tool in tools],
            "call_seconds": round(time.perf_counter() - started, 3),
            "result_starts": message_text(result)[:60],
        }
    finally:
        server.terminate()
        server.wait(timeout=10)


def tool_schemas(in_process, mcp_tool) -> dict[str, Any]:
    left, right = convert_to_openai_tool(in_process), convert_to_openai_tool(mcp_tool)
    return {"in_process": left, "mcp": right, "identical": left == right}


async def run_mcp_agent(agent, question: Question, corpus: list[Chunk]):
    started = time.perf_counter()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question.question}]},
        config={"recursion_limit": module4.MAX_STEPS * 2 + 1},
    )
    seconds = time.perf_counter() - started
    messages = result["messages"]
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage) and m.name == "search_course"]
    searches = [m for m in tool_messages if m.status != "error"]
    retrieved: list[Chunk] = []
    for message in searches:
        for chunk in chunks_in(message_text(message.content), corpus):
            if chunk.id not in {c.id for c in retrieved}:
                retrieved.append(chunk)
    run = module4.Run(
        question=question.question,
        answerable=question.answerable,
        answer=str(ai_messages[-1].content).strip() if ai_messages else "",
        retrieved_ids=[chunk.id for chunk in retrieved],
        searches=len(searches),
        attempted_calls=sum(len(m.tool_calls) for m in ai_messages),
        valid_calls=len(searches),
        model_calls=len(ai_messages),
        seconds=seconds,
    )
    content_type = type(tool_messages[0].content).__name__ if tool_messages else None
    return run, content_type


async def compare_agents(questions: list[Question], corpus: list[Chunk]) -> dict[str, Any]:
    store = ChromaStore(collection="module_05_spike")
    index(store, corpus)
    in_process_runs = []
    try:
        for number, question in enumerate(questions, start=1):
            run = module4_langgraph.run_create_agent(store, question)
            in_process_runs.append(run)
            print(f"in-process {number:>2}/{len(questions)} searches={run.searches} calls={run.model_calls} seconds={run.seconds:.1f}", flush=True)
        in_process_tool = module4_langgraph.search_tool(store, [], {"valid": 0})
    finally:
        store.close()

    client = MultiServerMCPClient(STDIO)
    mcp_runs, content_types = [], set()
    started = time.perf_counter()
    async with client.session("course") as session:
        session_seconds = time.perf_counter() - started
        tools = await load_mcp_tools(session)
        model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
        agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
        for number, question in enumerate(questions, start=1):
            run, content_type = await run_mcp_agent(agent, question, corpus)
            mcp_runs.append(run)
            content_types.add(content_type)
            print(f"MCP        {number:>2}/{len(questions)} searches={run.searches} calls={run.model_calls} seconds={run.seconds:.1f}", flush=True)

    result: dict[str, Any] = {
        "schemas": tool_schemas(in_process_tool, tools[0]),
        "mcp_session_startup_seconds": round(session_seconds, 2),
        "mcp_tool_message_content_types": sorted(str(t) for t in content_types),
        "multi_search_questions": {
            "in_process": sum(run.searches > 1 for run in in_process_runs),
            "mcp": sum(run.searches > 1 for run in mcp_runs),
        },
        "in_process_runs": [asdict(run) for run in in_process_runs],
        "mcp_runs": [asdict(run) for run in mcp_runs],
    }
    if not SKIP_ANSWERS:
        print("Scoring both with Module 2's judge...", flush=True)
        result["in_process_metrics"] = module4.answer_metrics(in_process_runs, questions)
        result["mcp_metrics"] = module4.answer_metrics(mcp_runs, questions)
    return result


async def main() -> int:
    corpus = load_corpus()
    all_questions = load_questions()
    questions = all_questions[:MAX_QUESTIONS] if MAX_QUESTIONS else all_questions
    result: dict[str, Any] = {
        "run_date": time.strftime("%Y-%m-%d"),
        "model": MODEL,
        "versions": {p: version(p) for p in ["mcp", "langchain-mcp-adapters", "langchain", "langgraph", "langchain-ollama"]},
        "imports": confirm_imports(),
        "module4_imports": [str(Path(m.__file__).relative_to(bootstrap.REPOSITORY_ROOT)) for m in (module4, module4_langgraph)],
        "questions": len(questions),
    }
    print("Adapter session modes...", flush=True)
    result["adapter_session_modes"] = await adapter_session_modes()
    print("Streamable HTTP...", flush=True)
    result["streamable_http"] = await streamable_http_check()
    print(f"Agents on {len(questions)} questions...", flush=True)
    result["comparison"] = await compare_agents(questions, corpus)

    RESULTS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH}")
    summary = {k: v for k, v in result.items() if k != "comparison"}
    summary["comparison"] = {k: v for k, v in result["comparison"].items() if not k.endswith("_runs") and k != "schemas"}
    summary["schemas_identical"] = result["comparison"]["schemas"]["identical"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
