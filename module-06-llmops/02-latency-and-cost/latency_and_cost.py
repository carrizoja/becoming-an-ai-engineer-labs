"""Measure the agent on the 19 questions: tokens, latency, where the time goes, and what it would cost.

The agent is Module 4's `create_agent` agent (llama3.1:8b, temperature 0) with `search_course`
from Module 5's course server over stdio, as in exercise 01. The script runs the questions twice:
1. untraced, in a child process that loads no instrumentation, to measure tracing's overhead;
2. traced into a local Phoenix, streaming each answer to time its first token.

It reports, per question and over the run: input and output tokens (from the model's usage
metadata), p50 and p95 latency, time to the first answer token, the share of time in model
calls, the server's search, the MCP transport, and the agent itself (from the spans), the
tracing overhead, and the cost of the same tokens at the hosted prices in `prices.json`.

Run from the repository root (needs Ollama; about 3 minutes on a laptop GPU):
    uv run module-06-llmops/02-latency-and-cost/latency_and_cost.py
    MAX_QUESTIONS=3 uv run module-06-llmops/02-latency-and-cost/latency_and_cost.py
    QUESTIONS_PER_DAY=500 uv run module-06-llmops/02-latency-and-cost/latency_and_cost.py
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# The server process inherits this environment; keep LiteLLM off its stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import tracing  # noqa: E402

PROJECT = "module-06-latency"
MODEL = os.getenv("MODEL", "llama3.1:8b")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))
QUESTIONS_PER_DAY = int(os.getenv("QUESTIONS_PER_DAY", "10000"))
HERE = Path(__file__).resolve().parent
PRICES_PATH = HERE / "prices.json"
RESULTS_PATH = HERE / "results.json"


@dataclass
class Run:
    question: str
    seconds: float
    first_token_seconds: float | None
    input_tokens: int
    output_tokens: int
    model_calls: int
    answer: str


# ---------------------------------------------------------------- measuring


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of the values at or below it."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def time_breakdown(spans: list[tracing.Span]) -> dict[str, float]:
    """Milliseconds of one agent trace spent in model calls, the server's search, the MCP
    transport (the tool call minus the search inside it), and the agent itself (the rest)."""
    total = sum(span.ms for span in spans if span.name == "LangGraph")
    model = sum(span.ms for span in spans if span.kind == "LLM")
    tool = sum(span.ms for span in spans if span.kind == "TOOL")
    search = sum(span.ms for span in spans if span.kind == "RETRIEVER")
    return {"total": total, "model": model, "search": search, "transport": tool - search,
            "agent": total - model - tool}


def agent_traces(traces: dict[str, list[tracing.Span]]) -> list[list[tracing.Span]]:
    """The agent runs' traces, in the order the questions were asked."""
    runs = [spans for spans in traces.values() if any(span.name == "LangGraph" for span in spans)]
    return sorted(runs, key=lambda spans: min(span.start for span in spans))


def cost(input_tokens: float, output_tokens: float, price: dict[str, Any]) -> float:
    """USD for the given tokens at a price in USD per million tokens."""
    return (input_tokens * price["input_per_million"] + output_tokens * price["output_per_million"]) / 1_000_000


def load_prices(path: Path = PRICES_PATH) -> dict[str, Any]:
    prices = json.loads(path.read_text(encoding="utf-8"))
    for price in prices["models"]:
        missing = {"model", "input_per_million", "output_per_million", "source"} - price.keys()
        if missing:
            raise ValueError(f"{path.name}: {price.get('model', '?')} is missing {sorted(missing)}")
    return prices


# ---------------------------------------------------------------- running the agent


def answer_text(messages: list) -> str:
    content = messages[-1].content
    if isinstance(content, list):
        content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return str(content).strip()


async def run_questions(traced: bool, endpoint: str | None = None) -> list[Run]:
    """Answer the questions over one server session. With `traced`, call `register_tracing` first."""
    import bootstrap
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langchain_ollama import ChatOllama
    from rag.data import load_questions

    module4, _ = bootstrap.load_module4()
    questions = load_questions()[: MAX_QUESTIONS or None]
    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
    server, env, interceptors = bootstrap.COURSE_SERVER, {**os.environ, "LOG_LEVEL": "WARNING"}, []
    if traced:
        server = MODULE_6 / "traced_server.py"
        env.update({"PHOENIX_PROJECT": PROJECT, "PHOENIX_ENDPOINT": endpoint or ""})
        interceptors = [tracing.tool_span_interceptor()]
    client = MultiServerMCPClient({"course": {"transport": "stdio", "command": sys.executable,
                                              "args": [str(server)], "env": env}})
    runs = []
    async with client.session("course") as session:
        tools = await load_mcp_tools(session, tool_interceptors=interceptors)
        agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
        for question in questions:
            started, first_token, state = time.perf_counter(), None, None
            async for mode, chunk in agent.astream(
                {"messages": [{"role": "user", "content": question.question}]},
                config={"recursion_limit": module4.MAX_STEPS * 2 + 1},
                stream_mode=["messages", "values"],
            ):
                if mode == "values":
                    state = chunk
                elif first_token is None and isinstance(chunk[0].content, str) and chunk[0].content.strip() \
                        and chunk[1].get("langgraph_node") == "model":
                    first_token = time.perf_counter() - started  # the first answer text the user sees
            seconds = time.perf_counter() - started
            replies = [message for message in state["messages"] if isinstance(message, AIMessage)]
            usage = [message.usage_metadata or {} for message in replies]
            runs.append(Run(question.question, seconds, first_token,
                            sum(item.get("input_tokens", 0) for item in usage),
                            sum(item.get("output_tokens", 0) for item in usage),
                            len(replies), answer_text(state["messages"])))
            print(f"  {len(runs):2}/{len(questions)} {seconds:5.2f} s  {question.question}", flush=True)
    return runs


def untraced_in_child() -> list[Run]:
    """Run the untraced pass in a fresh process: once tracing is registered in this process, the
    instrumented functions stay in place, so the comparison needs a process without them."""
    with tempfile.TemporaryDirectory(prefix="untraced-") as folder:
        output = Path(folder) / "runs.json"
        subprocess.run([sys.executable, "-W", "ignore", __file__, "untraced", str(output)], check=True)
        return [Run(**run) for run in json.loads(output.read_text(encoding="utf-8"))]


# ---------------------------------------------------------------- report


def summarize(untraced: list[Run], traced: list[Run], breakdowns: list[dict[str, float]],
              prices: dict[str, Any]) -> dict[str, Any]:
    seconds = [run.seconds for run in traced]
    first_tokens = [run.first_token_seconds for run in traced if run.first_token_seconds is not None]
    input_tokens = statistics.mean(run.input_tokens for run in traced)
    output_tokens = statistics.mean(run.output_tokens for run in traced)
    totals = {part: sum(item[part] for item in breakdowns) for part in ("total", "model", "search", "transport", "agent")}
    monthly = QUESTIONS_PER_DAY * 30
    return {
        "model": MODEL,
        "questions": len(traced),
        "tokens_per_question": {"input": round(input_tokens, 1), "output": round(output_tokens, 1)},
        "model_calls_per_question": round(statistics.mean(run.model_calls for run in traced), 2),
        "latency_seconds": {"p50": round(percentile(seconds, 50), 2), "p95": round(percentile(seconds, 95), 2),
                            "max": round(max(seconds), 2), "mean": round(statistics.mean(seconds), 2)},
        "first_token_seconds": {"p50": round(percentile(first_tokens, 50), 2),
                                "p95": round(percentile(first_tokens, 95), 2)} if first_tokens else None,
        "time_share": {part: round(totals[part] / totals["total"], 4) for part in ("model", "search", "transport", "agent")},
        "time_ms_per_question": {part: round(value / len(breakdowns), 1) for part, value in totals.items()},
        "tracing_overhead": {
            "untraced_mean_seconds": round(statistics.mean(run.seconds for run in untraced), 3),
            "traced_mean_seconds": round(statistics.mean(seconds), 3),
            "answers_equal": f"{sum(a.answer == b.answer for a, b in zip(untraced, traced))}/{len(traced)}",
        },
        "cost": {
            "prices_checked": prices["checked"],
            "questions_per_month": monthly,
            "models": [{"model": price["model"], "per_question_usd": round(cost(input_tokens, output_tokens, price), 6),
                        "per_month_usd": round(cost(input_tokens, output_tokens, price) * monthly, 2),
                        "source": price["source"]} for price in prices["models"]],
        },
    }


def print_report(summary: dict[str, Any]) -> None:
    tokens, latency, first = summary["tokens_per_question"], summary["latency_seconds"], summary["first_token_seconds"]
    overhead, share = summary["tracing_overhead"], summary["time_share"]
    print(f"\n{summary['questions']} questions, {summary['model_calls_per_question']} model calls per question")
    print(f"Tokens per question: {tokens['input']} in, {tokens['output']} out")
    print(f"Latency: p50 {latency['p50']} s, p95 {latency['p95']} s, max {latency['max']} s")
    if first:
        print(f"Time to first answer token: p50 {first['p50']} s, p95 {first['p95']} s")
    print("Where the time goes: " + ", ".join(f"{part} {share[part]:.1%}" for part in share))
    print(f"Tracing overhead: {overhead['untraced_mean_seconds']} s untraced vs {overhead['traced_mean_seconds']} s traced "
          f"per question; answers equal {overhead['answers_equal']}")
    print(f"\nThe same tokens at hosted prices (checked {summary['cost']['prices_checked']}), "
          f"{summary['cost']['questions_per_month']:,} questions a month:")
    for row in summary["cost"]["models"]:
        print(f"  {row['model']:<20} ${row['per_question_usd']:.6f} per question, ${row['per_month_usd']:,.2f} a month")
    print("  (Counted with llama3.1's tokenizer; each hosted model's tokenizer gives somewhat different counts.)")


def main() -> int:
    prices = load_prices()
    print("1. Untraced", flush=True)
    untraced = untraced_in_child()
    print("2. Traced and streamed", flush=True)
    with tracing.phoenix() as url:
        provider = tracing.register_tracing(PROJECT, f"{url}/v1/traces")
        traced = asyncio.run(run_questions(traced=True, endpoint=f"{url}/v1/traces"))
        provider.force_flush()
        for _ in range(20):  # the server's spans arrive from another process; give them a moment
            traces = agent_traces(tracing.fetch_traces(url, PROJECT))
            if len(traces) == len(traced) and all(any(s.kind == "RETRIEVER" for s in spans) for spans in traces):
                break
            time.sleep(0.5)
        if len(traces) != len(traced):
            raise RuntimeError(f"expected {len(traced)} agent traces, found {len(traces)}")
    summary = summarize(untraced, traced, [time_breakdown(spans) for spans in traces], prices)
    print_report(summary)
    summary["runs"] = {"untraced": [asdict(run) for run in untraced], "traced": [asdict(run) for run in traced]}
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_6.parent)}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["untraced"]:
        runs = asyncio.run(run_questions(traced=False))
        Path(sys.argv[2]).write_text(json.dumps([asdict(run) for run in runs]), encoding="utf-8")
    else:
        raise SystemExit(main())
