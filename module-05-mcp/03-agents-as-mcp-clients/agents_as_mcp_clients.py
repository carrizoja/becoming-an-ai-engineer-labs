"""Run Module 4's `create_agent` agent with its in-process tool and with the same tool over MCP.

Both agents use llama3.1:8b, Module 4's system prompt, and a tool named `search_course`.
The only difference is where the tool runs: in this process, or in the course server
(`module-05-mcp/course_server.py`) reached over stdio through `langchain-mcp-adapters`.

The script reports:
1. the tool schema the model receives from each version, and whether they are identical;
2. the transport overhead: server start-up, one call with the adapter's default tools (a new
   server per call), and the time per call over one persistent session against in-process;
3. Module 4's lesson 2 metrics on the 19 questions, for both versions;
4. Module 4's trajectory metrics on `agent_tasks.json`, for both versions.

Run from the repository root (needs Ollama; about 10 minutes on a laptop GPU):
    uv run module-05-mcp/03-agents-as-mcp-clients/agents_as_mcp_clients.py

Shorter probes:
    MAX_QUESTIONS=3 MAX_TASKS=3 uv run module-05-mcp/03-agents-as-mcp-clients/agents_as_mcp_clients.py
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# The adapter starts the server with this process's environment; keep LiteLLM off stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_5 = Path(__file__).resolve().parents[1]
if str(MODULE_5) not in sys.path:
    sys.path.insert(0, str(MODULE_5))

import bootstrap
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from rag.data import Chunk, Question, load_corpus, load_questions

module4, module4_langgraph = bootstrap.load_module4()
evaluation = bootstrap._load("module4_evaluate", bootstrap.MODULE_4 / "04-evaluating-agents" / "evaluate_agents.py")

MODEL = os.getenv("MODEL", "llama3.1:8b")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))
MAX_TASKS = int(os.getenv("MAX_TASKS", "0"))
SERVER = MODULE_5 / "course_server.py"
RESULTS_PATH = Path(__file__).with_name("results.json")
# The server logs every request at INFO on stderr; keep warnings and errors only.
CONNECTIONS = {
    "course": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(SERVER)],
        "env": {**os.environ, "LOG_LEVEL": "WARNING"},
    }
}


def message_text(content: Any) -> str:
    """MCP tool results arrive as content blocks; in-process results arrive as a string."""
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))


def chunks_in(text: str, corpus: list[Chunk]) -> list[Chunk]:
    """Recover chunks from a tool result, which shows lesson, heading, and text but no chunk id."""
    found = [(text.find(f"({c.lesson_title} > {c.heading})\n{c.text}"), c) for c in corpus]
    return [chunk for position, chunk in sorted(found, key=lambda pair: pair[0]) if position >= 0]


def run_from_messages(question: Question, messages: list, corpus: list[Chunk], seconds: float):
    """Build Module 4's Run from the MCP agent's messages, so both versions are scored alike.

    The in-process tool counts its own calls and sources; the MCP tool runs in another
    process, so the client reads the same facts back from the conversation.
    """
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    searches = [m for m in messages if isinstance(m, ToolMessage) and m.name == "search_course" and m.status != "error"]
    retrieved: list[Chunk] = []
    for message in searches:
        for chunk in chunks_in(message_text(message.content), corpus):
            if chunk.id not in {c.id for c in retrieved}:
                retrieved.append(chunk)
    return module4.Run(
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


def overhead(in_process: list[float], mcp: list[float], identical: int) -> dict[str, Any]:
    left, right = statistics.mean(in_process), statistics.mean(mcp)
    return {
        "calls": len(mcp),
        "identical_results": f"{identical}/{len(mcp)}",
        "in_process_seconds_per_call": round(left, 4),
        "mcp_seconds_per_call": round(right, 4),
        "added_seconds_per_call": round(right - left, 4),
    }


def describe_error(error: Exception) -> str:
    """The error type and its first line; many errors (a bare TimeoutError) carry no message."""
    lines = str(error).strip().splitlines()
    return f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__


def error_run(question: Question, seconds: float, error: Exception):
    return module4.Run(
        question=question.question,
        answerable=question.answerable,
        answer="",
        retrieved_ids=[],
        searches=0,
        attempted_calls=0,
        valid_calls=0,
        model_calls=0,
        seconds=seconds,
        error=describe_error(error),
    )


async def run_mcp_agent(agent, question: Question, corpus: list[Chunk]):
    started = time.perf_counter()
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question.question}]},
            config={"recursion_limit": module4.MAX_STEPS * 2 + 1},
        )
    except Exception as error:  # a crashed run (for example the recursion limit) is a failed trajectory
        return error_run(question, time.perf_counter() - started, error)
    return run_from_messages(question, result["messages"], corpus, time.perf_counter() - started)


async def measure_transport(store, mcp_tool, queries: list[str]) -> dict[str, Any]:
    print("Transport overhead: the adapter's default tools start a new server for each call...", flush=True)
    default_tools = await MultiServerMCPClient(CONNECTIONS).get_tools()
    started = time.perf_counter()
    await default_tools[0].ainvoke({"query": queries[0]})
    default_call = time.perf_counter() - started

    in_process_times, mcp_times, identical = [], [], 0
    for query in queries:
        # A fresh in-process tool per call numbers its sources from [1], as the server does.
        tool = module4_langgraph.search_tool(store, [], {"valid": 0})
        started = time.perf_counter()
        local = tool.invoke({"query": query})
        in_process_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        remote = message_text(await mcp_tool.ainvoke({"query": query}))
        mcp_times.append(time.perf_counter() - started)
        identical += local == remote
    return {"default_tool_call_seconds": round(default_call, 2), **overhead(in_process_times, mcp_times, identical)}


def schemas(in_process_tool, mcp_tool) -> dict[str, Any]:
    left, right = convert_to_openai_tool(in_process_tool), convert_to_openai_tool(mcp_tool)
    return {"in_process": left, "mcp": right, "identical": left == right}


async def run_both(name: str, items: list[Question], store, mcp_agent, corpus: list[Chunk]):
    in_process = evaluation.safe(module4_langgraph.run_create_agent)
    runs: dict[str, list] = {"in-process": [], "MCP": []}
    for number, question in enumerate(items, start=1):
        pair = [("in-process", in_process(store, question)), ("MCP", await run_mcp_agent(mcp_agent, question, corpus))]
        for version, run in pair:
            runs[version].append(run)
            print(
                f"{name} {number:>2}/{len(items)} {version:<10} searches={run.searches} calls={run.model_calls} "
                f"seconds={run.seconds:.1f} error={run.error or '-'}",
                flush=True,
            )
    return runs


def print_schemas(result: dict[str, Any]) -> None:
    print("\n1. Tool schema the model receives")
    print(f"   in-process: {json.dumps(result['in_process']['function'])}")
    print(f"   MCP:        {json.dumps(result['mcp']['function'])}")
    print(f"   identical: {result['identical']}")


def print_transport(startup: float, result: dict[str, Any]) -> None:
    print("\n2. Transport overhead")
    print(f"   server start-up and handshake (once per session): {startup:.1f} s")
    print(f"   one call with the adapter's default tools (new server per call): {result['default_tool_call_seconds']:.1f} s")
    print(f"   per call over one session, {result['calls']} queries, identical results {result['identical_results']}:")
    print(f"     in-process {result['in_process_seconds_per_call'] * 1000:.1f} ms, "
          f"MCP {result['mcp_seconds_per_call'] * 1000:.1f} ms, "
          f"added {result['added_seconds_per_call'] * 1000:.1f} ms")


def print_metrics(metrics: dict[str, dict[str, Any]], searches: dict[str, int], added: float) -> None:
    rows = [
        ("recall@5", "recall_at_5", "{:.2f}"),
        ("hit@5", "hit_at_5", "{}"),
        ("questions searched", "questions_searched", "{}"),
        ("searches/question", "searches_per_question", "{:.2f}"),
        ("faithfulness", "faithfulness", "{}"),
        ("refusal", "refusal", "{}"),
        ("model calls/question", "model_calls_per_question", "{:.2f}"),
        ("seconds/question", "seconds_per_question", "{:.2f}"),
    ]
    print("\n3. Module 4's lesson 2 metrics on the questions")
    print(f"   {'metric':<22} {'in-process':>10} {'MCP':>10}")
    for label, key, form in rows:
        print(f"   {label:<22} {form.format(metrics['in-process'][key]):>10} {form.format(metrics['MCP'][key]):>10}")
    for version, count in searches.items():
        print(f"   transport share for {version}: {count} searches x {added * 1000:.1f} ms = {count * added:.2f} s in total")


async def main() -> int:
    from rag.adapters.chroma_store import ChromaStore
    from rag.pipeline import index

    corpus = load_corpus()
    chunks_by_id = {chunk.id: chunk for chunk in corpus}
    questions = load_questions()[: MAX_QUESTIONS or None]
    tasks = evaluation.load_tasks()[: MAX_TASKS or None]
    assess = bootstrap.load_module2_evaluation().assess

    store = ChromaStore(collection="module_05_agents")
    index(store, corpus)
    started_all = time.perf_counter()
    try:
        client = MultiServerMCPClient(CONNECTIONS)
        started = time.perf_counter()
        async with client.session("course") as session:
            startup = time.perf_counter() - started
            mcp_tools = await load_mcp_tools(session)
            print(f"MCP session open in {startup:.1f} s; tools: {[tool.name for tool in mcp_tools]}", flush=True)
            mcp_tool = mcp_tools[0]
            schema_result = schemas(module4_langgraph.search_tool(store, [], {"valid": 0}), mcp_tool)
            transport = await measure_transport(store, mcp_tool, [q.question for q in load_questions()])

            model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
            mcp_agent = create_agent(model=model, tools=mcp_tools, system_prompt=module4.SYSTEM_PROMPT)
            print(f"\nAgents on {len(questions)} questions...", flush=True)
            question_runs = await run_both("question", questions, store, mcp_agent, corpus)
            print(f"\nAgents on {len(tasks)} trajectory tasks...", flush=True)
            task_runs = await run_both("task", [task.question() for task in tasks], store, mcp_agent, corpus)

        print("\nScoring with Module 2's judge...", flush=True)
        metrics = {version: module4.answer_metrics(runs, questions) for version, runs in question_runs.items()}
        scores = {
            version: [evaluation.score_task(task, run, chunks_by_id, assess) for task, run in zip(tasks, runs)]
            for version, runs in task_runs.items()
        }
        trajectories = {version: evaluation.summarize(items) for version, items in scores.items()}

        print_schemas(schema_result)
        print_transport(startup, transport)
        searches = {version: sum(run.searches for run in runs) for version, runs in question_runs.items()}
        print_metrics(metrics, {"MCP": searches["MCP"]}, transport["added_seconds_per_call"])
        print("\n4. Module 4's trajectory metrics on agent_tasks.json")
        for version, items in scores.items():
            evaluation.print_task_rows(version, items)
        evaluation.print_summary(trajectories)
        print(f"\nTotal time: {time.perf_counter() - started_all:.0f} seconds")

        RESULTS_PATH.write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "questions": len(questions),
                    "tasks": len(tasks),
                    "schemas_identical": schema_result["identical"],
                    "mcp_session_startup_seconds": round(startup, 2),
                    "transport": transport,
                    "metrics": metrics,
                    "trajectory_metrics": trajectories,
                    "question_runs": {v: [asdict(r) for r in runs] for v, runs in question_runs.items()},
                    "task_scores": {v: [asdict(s) for s in items] for v, items in scores.items()},
                    "task_runs": {v: [asdict(r) for r in runs] for v, runs in task_runs.items()},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {RESULTS_PATH.relative_to(bootstrap.REPOSITORY_ROOT)}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
