"""Module 6 spike (task 1.1): tracing, its overhead, token usage, caching, and CPU-only timing.

Runs Module 4's `create_agent` agent (llama3.1:8b, temperature 0) with `search_course` loaded
from Module 5's course server over one stdio session. Each phase runs in its own process, so
tracing is registered before the instrumented libraries are imported, and the untraced phase
loads no instrumentation at all:
1. untraced: answers the questions and records time and token usage;
2. traced: the same with Phoenix on 127.0.0.1:6006, then checks that each question is one trace
   holding the agent, its model calls, the MCP tool call, and the server's search;
3. cache: three runs with LangChain's SQLite cache, comparing time, model calls served from the
   cache, and answers;
4. cpu: one question with the model on the CPU only.

Run from the repository root (needs Ollama; about 6 minutes on a laptop GPU):
    uv run module-06-llmops/spike.py
    MAX_QUESTIONS=3 uv run module-06-llmops/spike.py
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_6 = Path(__file__).resolve().parent
MODULE_5 = MODULE_6.parent / "module-05-mcp"
MODEL = os.getenv("MODEL", "llama3.1:8b")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))
PHOENIX_PORT = int(os.getenv("PHOENIX_PORT", "6006"))
PHOENIX_URL = f"http://127.0.0.1:{PHOENIX_PORT}"
PROJECT = "module-06-spike"
RESULTS_PATH = MODULE_6 / "spike-results.json"


# ---------------------------------------------------------------- one phase, in a child process


def run_phase(phase: str, output: Path) -> None:
    provider = None
    if phase == "traced":
        # Register before importing LangChain or the MCP adapter: the instrumentors wrap functions
        # on their modules, and a module that already imported a function by name keeps the original.
        from phoenix.otel import register

        provider = register(project_name=PROJECT, endpoint=f"{PHOENIX_URL}/v1/traces",
                            auto_instrument=True, batch=False, verbose=False)

    import asyncio

    sys.path.insert(0, str(MODULE_5))
    import bootstrap  # Module 5's bootstrap: Module 2's rag package and Module 4's agent code
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langchain_ollama import ChatOllama
    from rag.data import load_questions

    module4, _ = bootstrap.load_module4()
    questions = load_questions()[: MAX_QUESTIONS or None]
    if phase == "cpu":
        questions = questions[:1]
    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0,
                       **({"num_gpu": 0} if phase == "cpu" else {}))

    interceptors = []
    server = MODULE_5 / "course_server.py"
    env = {**os.environ, "LOG_LEVEL": "WARNING"}
    if phase == "traced":
        from openinference.instrumentation.langchain import get_current_span
        from opentelemetry import trace

        async def in_tool_span(request, handler):
            # The LangChain instrumentor records spans through callbacks but does not make them
            # current, so the MCP client would send no trace context. Make the tool span current.
            span = get_current_span()
            if span is None:
                return await handler(request)
            with trace.use_span(span, end_on_exit=False):
                return await handler(request)

        interceptors = [in_tool_span]
        server = MODULE_6 / "spike_traced_server.py"
        env.update({"PHOENIX_PROJECT": PROJECT, "PHOENIX_ENDPOINT": f"{PHOENIX_URL}/v1/traces"})

    def answer_text(messages: list) -> str:
        content = messages[-1].content
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
        return str(content).strip()

    def usage(messages: list) -> dict[str, int]:
        totals = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "calls_with_usage": 0}
        for message in messages:
            if isinstance(message, AIMessage):
                totals["model_calls"] += 1
                if message.usage_metadata:
                    totals["calls_with_usage"] += 1
                    totals["input_tokens"] += message.usage_metadata.get("input_tokens", 0)
                    totals["output_tokens"] += message.usage_metadata.get("output_tokens", 0)
        return totals

    async def one_pass(agent) -> list[dict[str, Any]]:
        runs = []
        for question in questions:
            started = time.perf_counter()
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": question.question}]},
                config={"recursion_limit": module4.MAX_STEPS * 2 + 1},
            )
            runs.append({"question": question.question, "seconds": time.perf_counter() - started,
                         "answer": answer_text(result["messages"]), **usage(result["messages"])})
        return runs

    async def main() -> dict[str, Any]:
        client = MultiServerMCPClient({"course": {"transport": "stdio", "command": sys.executable,
                                                  "args": [str(server)], "env": env}})
        async with client.session("course") as session:
            tools = await load_mcp_tools(session, tool_interceptors=interceptors)
            agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
            if phase != "cache":
                return {"runs": await one_pass(agent)}

            import sqlite3

            from langchain_community.cache import SQLiteCache
            from langchain_core.globals import set_llm_cache

            with tempfile.TemporaryDirectory(prefix="llm-cache-") as cache_dir:
                database = Path(cache_dir) / "cache.db"
                set_llm_cache(SQLiteCache(database_path=str(database)))
                passes, rows = [], []
                for _ in range(3):
                    passes.append(await one_pass(agent))
                    with sqlite3.connect(database) as connection:
                        rows.append(connection.execute("select count(*) from full_llm_cache").fetchone()[0])
                set_llm_cache(None)
            return {"passes": passes, "cache_rows_after_each_pass": rows}

    result = asyncio.run(main())
    if provider is not None:
        provider.force_flush()
    output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- orchestration


def start_phoenix(working_dir: str) -> subprocess.Popen:
    env = {**os.environ, "PHOENIX_HOST": "127.0.0.1", "PHOENIX_PORT": str(PHOENIX_PORT),
           "PHOENIX_GRPC_PORT": os.getenv("PHOENIX_GRPC_PORT", "4317"), "PHOENIX_WORKING_DIR": working_dir}
    log = open(Path(working_dir) / "phoenix.log", "w")
    process = subprocess.Popen([sys.executable, "-m", "phoenix.server.main", "serve"],
                               env=env, stdout=subprocess.DEVNULL, stderr=log)
    started = time.perf_counter()
    while time.perf_counter() - started < 90:
        try:
            with urllib.request.urlopen(f"{PHOENIX_URL}/healthz", timeout=1) as response:
                if response.status == 200:
                    print(f"  Phoenix ready on {PHOENIX_URL} in {time.perf_counter() - started:.1f} s", flush=True)
                    return process
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise RuntimeError(f"Phoenix did not start; see {working_dir}/phoenix.log")


def child(phase: str, scratch: Path) -> dict[str, Any]:
    output = scratch / f"{phase}.json"
    started = time.perf_counter()
    subprocess.run([sys.executable, "-W", "ignore", __file__, phase, str(output)], check=True)
    print(f"  phase {phase}: {time.perf_counter() - started:.0f} s", flush=True)
    return json.loads(output.read_text(encoding="utf-8"))


def span_summary() -> dict[str, Any]:
    from phoenix.client import Client

    frame = Client(base_url=PHOENIX_URL).spans.get_spans_dataframe(project_identifier=PROJECT, limit=10000)
    traces = list(frame.groupby("context.trace_id"))
    first = min(traces, key=lambda item: item[1]["start_time"].min())[1].sort_values("start_time")
    by_id = {row["context.span_id"]: row for _, row in first.iterrows()}

    def depth(row) -> int:
        level, parent = 0, row["parent_id"]
        while isinstance(parent, str) and parent in by_id:
            level, parent = level + 1, by_id[parent]["parent_id"]
        return level

    return {
        "total_spans": len(frame),
        "traces": len(traces),
        "traces_with_agent_and_server_search": sum(
            {"LangGraph", "retrieve"} <= set(spans["name"]) for _, spans in traces),
        "first_trace_tree": [
            {"depth": depth(row), "name": row["name"], "kind": row.get("span_kind"),
             "ms": round((row["end_time"] - row["start_time"]).total_seconds() * 1000, 1)}
            for _, row in first.iterrows()],
        "span_names": sorted(set(frame["name"])),
    }


def unload_model() -> None:
    """Unload the chat model. Ollama reuses a loaded model whatever `num_gpu` a later request asks
    for, so after the CPU-only phase every request would run on the CPU until it is unloaded."""
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    request = urllib.request.Request(f"{url}/api/generate", data=json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=60).read()


def mean_seconds(runs: list[dict[str, Any]]) -> float:
    return round(statistics.mean(run["seconds"] for run in runs), 3)


def main() -> int:
    started_all = time.perf_counter()
    results: dict[str, Any] = {"model": MODEL}
    with tempfile.TemporaryDirectory(prefix="module-06-spike-") as scratch_dir:
        scratch = Path(scratch_dir)
        unload_model()
        print("1. Untraced", flush=True)
        untraced = child("untraced", scratch)["runs"]
        print("2. Traced", flush=True)
        phoenix = start_phoenix(str(scratch))
        try:
            traced = child("traced", scratch)["runs"]
            time.sleep(2)
            results["spans"] = span_summary()
        finally:
            phoenix.terminate()
            phoenix.wait(timeout=30)
        print("3. SQLite cache, three passes", flush=True)
        cache = child("cache", scratch)
        print("4. One question on the CPU only", flush=True)
        try:
            cpu = child("cpu", scratch)["runs"]
        finally:
            unload_model()

    passes = cache["passes"]
    results.update({
        "questions": len(untraced),
        "untraced_seconds_per_question": mean_seconds(untraced),
        "traced_seconds_per_question": mean_seconds(traced),
        "traced_answers_equal_untraced": f"{sum(a['answer'] == b['answer'] for a, b in zip(untraced, traced))}/{len(untraced)}",
        "usage_reported": f"{sum(r['calls_with_usage'] for r in untraced)}/{sum(r['model_calls'] for r in untraced)} model calls",
        "tokens_per_question": {"input": round(statistics.mean(r["input_tokens"] for r in untraced), 1),
                                "output": round(statistics.mean(r["output_tokens"] for r in untraced), 1)},
        "model_calls_per_question": round(statistics.mean(r["model_calls"] for r in untraced), 2),
        "cache_seconds_per_question_by_pass": [mean_seconds(p) for p in passes],
        "cache_rows_after_each_pass": cache["cache_rows_after_each_pass"],
        "cache_answers_equal_first_pass": [
            f"{sum(a['answer'] == b['answer'] for a, b in zip(passes[0], p))}/{len(p)}" for p in passes],
        "cpu_only_seconds_one_question": round(cpu[0]["seconds"], 2),
        "gpu_seconds_same_question": round(untraced[0]["seconds"], 2),
        "total_seconds": round(time.perf_counter() - started_all, 1),
        "runs": {"untraced": untraced, "traced": traced, "cache": passes, "cpu": cpu},
    })
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k not in ("runs", "spans")}, indent=2))
    print(json.dumps({k: v for k, v in results["spans"].items() if k != "first_trace_tree"}, indent=2))
    for span in results["spans"]["first_trace_tree"]:
        print(f"  {'  ' * span['depth']}{span['name']} ({span['kind']}) {span['ms']} ms")
    print(f"Wrote {RESULTS_PATH.relative_to(MODULE_6.parent)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_phase(sys.argv[1], Path(sys.argv[2]))
    else:
        raise SystemExit(main())
