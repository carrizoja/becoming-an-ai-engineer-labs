"""A regression gate: score the agent, compare with a committed baseline, and fail on a drop.

The agent is Module 4's `create_agent` agent (llama3.1:8b, temperature 0) with `search_course`
from Module 5's course server. Each run is scored with Module 2's retrieval metrics and
Module 2's faithfulness judge. The gate compares each metric with `baseline.json` and exits 1
when one falls below its baseline by more than its tolerance.

Two ways to run it:
- `live` runs the agent and the judge (needs Ollama; about 2 minutes on a laptop GPU). Run it
  before merging a change to prompts, tools, or models. `--inject-regression` replaces the tool's
  description with a misleading one, to see the gate fail.
- `check <outputs.json>` scores recorded outputs: the runs and the judge's verdicts, saved by a
  live run. It needs no model, so CI runs it on every pull request.

Run from the repository root:
    uv run module-06-llmops/04-regression-gate/regression_gate.py live
    uv run module-06-llmops/04-regression-gate/regression_gate.py live --inject-regression
    uv run module-06-llmops/04-regression-gate/regression_gate.py check module-06-llmops/04-regression-gate/recorded-outputs.json
    uv run module-06-llmops/04-regression-gate/regression_gate.py live --update-baseline
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

# The server process inherits this environment; keep LiteLLM off its stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import bootstrap  # noqa: E402

HERE = Path(__file__).resolve().parent
BASELINE_PATH = HERE / "baseline.json"
RECORDED_PATH = HERE / "recorded-outputs.json"
MODEL = os.getenv("MODEL", "llama3.1:8b")
K = 5  # Module 4's lesson 2 scores retrieval at 5

# The injected regression: a description that tells the model the tool is for something else.
MISLEADING_DESCRIPTION = "Look up today's weather forecast for a city."

# Verdicts of an answer that cites sources that exist. A refusal of an answerable question is not
# one: counting it would reward the agent for giving up, which is what a broken tool causes.
CITED_VERDICTS = {"faithful", "unfaithful", "judge error"}

METRICS = {
    "recall_at_5": "share of the expected chunks the agent retrieved, answerable questions",
    "hit_rate_at_5": "answerable questions with at least one expected chunk retrieved",
    "tool_call_rate": "answerable questions where the agent called the tool",
    "cited_answer_rate": "answerable questions answered with citations to existing sources",
    "faithfulness_rate": "judged answers the judge found faithful to their cited sources",
    "completed_rate": "questions that finished without an error",
}


@dataclass
class Output:
    """One question's recorded run: what the gate needs to score it without a model."""

    question: str
    answerable: bool
    answer: str
    retrieved_ids: list[str]
    attempted_calls: int
    verdict: str
    error: str | None = None


# ---------------------------------------------------------------- scoring (no model)


def score(outputs: list[Output]) -> dict[str, float]:
    """The gate's metrics, each between 0 and 1, higher is better.

    Refusing the unanswerable question is not gated: the baseline agent never refuses it (Module 4
    measured the same), and a metric at 0 cannot drop. Add it once the agent refuses reliably."""
    from rag.data import load_questions
    from rag.evaluation import score_retrieval

    questions = {question.question: question for question in load_questions()}
    unknown = [output.question for output in outputs if output.question not in questions]
    if unknown:
        raise ValueError(f"outputs for questions not in the dataset: {unknown[:3]}")
    answerable = [output for output in outputs if output.answerable]
    if not answerable:
        raise ValueError("no answerable questions in the outputs; nothing to score")
    retrieval = score_retrieval([(questions[output.question], output.retrieved_ids) for output in outputs], K)
    judged = [output for output in outputs if output.verdict in ("faithful", "unfaithful")]
    return {
        "recall_at_5": round(retrieval.recall, 4),
        "hit_rate_at_5": round(retrieval.hits / retrieval.total, 4),
        "tool_call_rate": round(sum(output.attempted_calls > 0 for output in answerable) / len(answerable), 4),
        "cited_answer_rate": round(sum(output.verdict in CITED_VERDICTS for output in answerable) / len(answerable), 4),
        "faithfulness_rate": round(sum(output.verdict == "faithful" for output in judged) / len(judged), 4) if judged else 0.0,
        "completed_rate": round(sum(output.error is None for output in outputs) / len(outputs), 4),
    }


def compare(current: dict[str, float], baseline: dict[str, Any]) -> list[str]:
    """One message per metric that fell below its baseline by more than its tolerance."""
    failures = []
    for name, expected in baseline["metrics"].items():
        tolerance = baseline["tolerances"][name]
        if name not in current:
            failures.append(f"{name}: missing from the current scores")
        elif current[name] < expected - tolerance:
            failures.append(f"{name}: {current[name]:.4f} < baseline {expected:.4f} - tolerance {tolerance:.4f}")
    return failures


def report(current: dict[str, float], baseline: dict[str, Any]) -> None:
    print(f"{'metric':<20} {'current':>8} {'baseline':>9} {'tolerance':>10}")
    for name, expected in baseline["metrics"].items():
        tolerance = baseline["tolerances"][name]
        mark = "FAIL" if current.get(name, -1) < expected - tolerance else "ok"
        print(f"{name:<20} {current.get(name, float('nan')):>8.4f} {expected:>9.4f} {tolerance:>10.4f}  {mark}")


def load_outputs(path: Path) -> list[Output]:
    return [Output(**item) for item in json.loads(path.read_text(encoding="utf-8"))["outputs"]]


def gate(outputs: list[Output], baseline: dict[str, Any]) -> int:
    current = score(outputs)
    report(current, baseline)
    failures = compare(current, baseline)
    if failures:
        print("\nGate FAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("\nGate passed.")
    return 0


# ---------------------------------------------------------------- live run (Ollama)


def _load_module5_client():
    """Module 5's exercise 03 turns the MCP agent's messages into Module 4's Run."""
    path = bootstrap.MODULE_5 / "03-agents-as-mcp-clients" / "agents_as_mcp_clients.py"
    spec = importlib.util.spec_from_file_location("agents_as_mcp_clients", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


async def run_live(inject_regression: bool) -> list[Output]:
    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langchain_ollama import ChatOllama
    from rag.data import load_corpus, load_questions

    module4, _ = bootstrap.load_module4()
    evaluation = bootstrap.load_module2_evaluation()
    client_code = _load_module5_client()
    corpus = load_corpus()
    chunks_by_id = {chunk.id: chunk for chunk in corpus}
    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
    client = MultiServerMCPClient({"course": {"transport": "stdio", "command": sys.executable,
                                              "args": [str(bootstrap.COURSE_SERVER)],
                                              "env": {**os.environ, "LOG_LEVEL": "WARNING"}}})
    outputs = []
    async with client.session("course") as session:
        tools = await load_mcp_tools(session)
        if inject_regression:
            tools[0].description = MISLEADING_DESCRIPTION
        agent = create_agent(model=model, tools=tools, system_prompt=module4.SYSTEM_PROMPT)
        questions = load_questions()
        for number, question in enumerate(questions, 1):
            run = await client_code.run_mcp_agent(agent, question, corpus)
            hits = [chunks_by_id[chunk_id] for chunk_id in run.retrieved_ids]
            verdict = "error" if run.error else evaluation.assess(question, run.answer, hits)[0]
            outputs.append(Output(run.question, run.answerable, run.answer, run.retrieved_ids,
                                  run.attempted_calls, verdict, run.error))
            print(f"  {number:2}/{len(questions)} {verdict:<16} {question.question}", flush=True)
    return outputs


def save_outputs(path: Path, outputs: list[Output], note: str) -> None:
    data = {"model": MODEL, "recorded": date.today().isoformat(), "note": note,
            "outputs": [asdict(output) for output in outputs]}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="run the agent and the judge, then the gate")
    live.add_argument("--inject-regression", action="store_true", help="give the tool a misleading description")
    live.add_argument("--save", type=Path, help="also save the outputs to this file")
    live.add_argument("--update-baseline", action="store_true",
                      help="record these outputs and their scores as the new baseline instead of gating")
    check = commands.add_parser("check", help="score recorded outputs, then the gate; needs no model")
    check.add_argument("outputs", type=Path)
    args = parser.parse_args(argv)

    if args.command == "check":
        return gate(load_outputs(args.outputs), json.loads(BASELINE_PATH.read_text(encoding="utf-8")))

    started = time.perf_counter()
    outputs = asyncio.run(run_live(args.inject_regression))
    print(f"Ran {len(outputs)} questions in {time.perf_counter() - started:.0f} s\n")
    note = "live run with the injected regression" if args.inject_regression else "live run"
    if args.save:
        save_outputs(args.save, outputs, note)
    if args.update_baseline:
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        baseline.update({"model": MODEL, "recorded": date.today().isoformat(), "metrics": score(outputs)})
        BASELINE_PATH.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        save_outputs(RECORDED_PATH, outputs, note)
        print(f"Updated {BASELINE_PATH.name} and {RECORDED_PATH.name}; review and commit both.")
        report(score(outputs), baseline)
        return 0
    return gate(outputs, json.loads(BASELINE_PATH.read_text(encoding="utf-8")))


if __name__ == "__main__":
    raise SystemExit(main())
