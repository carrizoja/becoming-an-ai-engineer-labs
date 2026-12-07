"""Trace one question through Module 4's agent and Module 5's course server, and print the trace.

The agent (`create_agent`, llama3.1:8b, temperature 0) loads `search_course` from the course
server over stdio. Tracing is on in both processes, and spans go to a Phoenix server that this
script starts on 127.0.0.1 and stops at the end. The script then reads the spans back from
Phoenix and prints the question's trace as a tree with durations: the agent, each model call,
the tool call, and the server's search inside it.

Run from the repository root (needs Ollama; about 30 s, most of it starting Phoenix):
    uv run module-06-llmops/01-tracing/tracing_an_agent.py
    QUESTION="What does temperature change?" uv run module-06-llmops/01-tracing/tracing_an_agent.py

To look at the trace in Phoenix's UI before it stops:
    KEEP_PHOENIX=1 uv run module-06-llmops/01-tracing/tracing_an_agent.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# The server process inherits this environment; keep LiteLLM off its stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import tracing  # noqa: E402

PROJECT = "module-06-tracing"
MODEL = os.getenv("MODEL", "llama3.1:8b")
QUESTION = os.getenv("QUESTION", "What is a token, and why does it matter for cost?")
TRACED_SERVER = MODULE_6 / "traced_server.py"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def question_trace(traces: dict[str, list[tracing.Span]]) -> list[tracing.Span]:
    """The trace of the agent run: the one whose root is the agent (`LangGraph`). Fails if the
    server's search landed in a trace of its own, which means the context did not propagate."""
    agent_traces = [spans for spans in traces.values() if any(span.name == "LangGraph" for span in spans)]
    if len(agent_traces) != 1:
        raise RuntimeError(f"expected one agent trace, found {len(agent_traces)}")
    spans = agent_traces[0]
    if not any(span.name == "retrieve" for span in spans):
        orphans = sum(1 for others in traces.values() if others is not spans for span in others if span.name == "retrieve")
        raise RuntimeError(f"the server's search is not in the agent's trace ({orphans} retrieve span(s) elsewhere)")
    return spans


def answer_text(messages: list) -> str:
    content = messages[-1].content
    if isinstance(content, list):
        content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return str(content).strip()


async def ask(question: str, endpoint: str) -> tuple[str, float, float]:
    """Answer one question with the agent; return the answer, the server's start-up time, and
    the time to answer. Runs after `register_tracing`, so the LangChain and
    MCP imports here load the instrumented functions."""
    import bootstrap
    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langchain_ollama import ChatOllama

    module4, _ = bootstrap.load_module4()
    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
    env = {**os.environ, "PHOENIX_PROJECT": PROJECT, "PHOENIX_ENDPOINT": endpoint}
    client = MultiServerMCPClient({"course": {"transport": "stdio", "command": sys.executable,
                                              "args": [str(TRACED_SERVER)], "env": env}})
    started = time.perf_counter()
    # The session's `async with` stops the server process when the block ends.
    async with client.session("course") as session:
        tools = await load_mcp_tools(session, tool_interceptors=[tracing.tool_span_interceptor()])
        start_up = time.perf_counter() - started  # the server indexes the corpus before it answers
        agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
        started = time.perf_counter()
        result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]},
                                     config={"recursion_limit": module4.MAX_STEPS * 2 + 1})
        seconds = time.perf_counter() - started
    return answer_text(result["messages"]), start_up, seconds


def main() -> int:
    with tracing.phoenix() as url:
        endpoint = f"{url}/v1/traces"
        provider = tracing.register_tracing(PROJECT, endpoint)
        print(f"Question: {QUESTION}", flush=True)
        answer, start_up, seconds = asyncio.run(ask(QUESTION, endpoint))
        provider.force_flush()
        print(f"Server started in {start_up:.1f} s", flush=True)
        print(f"Answer ({seconds:.2f} s): {answer}\n", flush=True)

        spans: list[tracing.Span] = []
        for _ in range(20):  # the server's spans arrive from another process; give them a moment
            traces = tracing.fetch_traces(url, PROJECT)
            try:
                spans = question_trace(traces)
                break
            except RuntimeError:
                time.sleep(0.5)
        else:
            spans = question_trace(traces)
        tree = tracing.span_tree(spans)
        print(f"One trace, {len(spans)} spans ({len(traces)} trace(s) in the project):")
        print(tracing.format_tree(tree))

        if os.getenv("KEEP_PHOENIX") == "1":
            input(f"\nOpen {url} to see the trace in Phoenix. Press Enter to stop it. ")

    results: dict[str, Any] = {
        "model": MODEL, "question": QUESTION, "answer": answer, "server_start_seconds": round(start_up, 2), "seconds": round(seconds, 3),
        "spans": len(spans), "tree": [line.__dict__ for line in tree],
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_6.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
