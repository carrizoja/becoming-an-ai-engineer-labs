"""Evaluate the adapter: the base model, the base model with the adapter, and llama3.1:8b on the 19
questions, the Module 6 gate on the result, and what the adapter costs outside its task.

1. The 19 questions, answered by all three through Module 2's pipeline: the same top 4 chunks and
   the same prompt, greedy decoding (temperature 0 for llama3.1:8b in Ollama). Retrieval does not
   depend on the answering model, so its metrics are identical for all three. llama3.1:8b judges
   faithfulness, as in exercise 01.
2. The gate: Module 6's metrics (`score`) plus `format_rate`, the share of answers in the format the
   adapter was trained for. The adapter's scores become `baseline.json`, with Module 6's tolerances,
   and Module 6's `compare` checks each model's run against it. The gate passes on the adapter's run;
   it fails on the base model's run when the adapter improved a metric by more than its tolerance.
3. Ten general prompts unrelated to the course (`general-prompts.json`), answered by the base model
   and the adapter and judged side by side by llama3.1:8b twice, with the order swapped; a model
   wins only when both orders agree. Answers that cite [n] or reply NOT_IN_SOURCES to a general
   prompt show the task's format leaking.

The base model and the adapter answer first: they share one model on the GPU, with the adapter
switched off for the base model. The GPU then is freed for Ollama, because llama3.1:8b and the
float32 model do not fit together on an 11 GB GPU.

Writes results.json, baseline.json, and outputs-<model>.json (the rows the gate scores) next to this
file. `check` runs the gate on recorded outputs without a model, so CI can run it.

Run from the repository root (needs an NVIDIA GPU, the `fine-tuning` group, and Ollama with
llama3.1:8b and nomic-embed-text; about 15 minutes on a GTX 1080 Ti):
    uv run --group fine-tuning module-07-fine-tuning/04-evaluating/evaluating.py
    uv run module-07-fine-tuning/04-evaluating/evaluating.py check module-07-fine-tuning/04-evaluating/outputs-base.json
    uv run module-07-fine-tuning/04-evaluating/evaluating.py check module-07-fine-tuning/04-evaluating/outputs-adapter.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import bootstrap  # noqa: E402
import evaluation  # noqa: E402
import models  # noqa: E402
from rag.data import Chunk, load_questions  # noqa: E402
from rag.embeddings import EMBED_MODEL  # noqa: E402
from rag.pipeline import NOT_IN_SOURCES, OLLAMA_URL, generate, model_extra  # noqa: E402

HERE = Path(__file__).resolve().parent
ADAPTER = MODULE_7 / "03-lora" / "adapter"
BASELINE_PATH = HERE / "baseline.json"
RESULTS_PATH = HERE / "results.json"
GENERAL_PROMPTS = HERE / "general-prompts.json"
MAX_NEW_TOKENS = 200
GENERAL_MAX_NEW_TOKENS = 400
FORMAT_TOLERANCE = 0.1  # about 2 answers of 19

SIDE_BY_SIDE_PROMPT = """Two assistants answered the same request. Judge which answer is more helpful,
correct, and complete for the request. Ignore length unless it hurts the answer.

Request:
{prompt}

Answer A:
{a}

Answer B:
{b}

Reply with exactly one word: A, B, or tie."""

_gate = None


def gate_module():
    global _gate
    if _gate is None:
        _gate = bootstrap.load_gate()
    return _gate


def _ids(chunks: list[Chunk | str]) -> list[str]:
    return [c if isinstance(c, str) else c.id for c in chunks]


def to_outputs(rows: list[dict[str, Any]], hits: list[list[Chunk | str]]) -> list[Any]:
    """Module 6's `Output` for each row. The pipeline always retrieves, so every question has one call."""
    gate = gate_module()
    return [gate.Output(question=r["question"], answerable=r["answerable"], answer=r["answer"],
                        retrieved_ids=_ids(chunks), attempted_calls=1, verdict=r["verdict"], error=None)
            for r, chunks in zip(rows, hits, strict=True)]


def scores(rows: list[dict[str, Any]], hits: list[list[Chunk | str]]) -> dict[str, float]:
    """Module 6's metrics for these rows, plus the format the adapter is trained for."""
    return {**gate_module().score(to_outputs(rows, hits)), "format_rate": evaluation.format_rate(rows)}


def make_baseline(current: dict[str, float], model: str) -> dict[str, Any]:
    tolerances = dict(json.loads((bootstrap.GATE.parent / "baseline.json").read_text())["tolerances"])
    tolerances["format_rate"] = FORMAT_TOLERANCE
    return {"model": model, "recorded": date.today().isoformat(), "tolerances": tolerances,
            "metrics": current}


def check(outputs_path: Path, baseline_path: Path = BASELINE_PATH) -> int:
    """Module 6's report and comparison, on recorded rows and Module 7's baseline. No model needed."""
    gate = gate_module()
    recorded = json.loads(outputs_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    current = scores(recorded["rows"], recorded["retrieved_ids"])
    gate.report(current, baseline)
    failures = gate.compare(current, baseline)
    if failures:
        print("\nGate FAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("\nGate passed.")
    return 0


def side_by_side_winner(first: str, swapped: str) -> str:
    """`first` judged A = base, B = adapter; `swapped` judged A = adapter, B = base. A model wins only
    when both orders pick it, which cancels the judge's preference for a position."""
    picks = {{"A": "base", "B": "adapter"}.get(first, "tie"), {"A": "adapter", "B": "base"}.get(swapped, "tie")}
    return picks.pop() if len(picks) == 1 else "tie"


# A citation marker stands apart from the word before it: "the capital [1]." is one, "list[0]" in
# code is not. Module 2's `cited_numbers` accepts both, which is right for course answers only.
CITATION = re.compile(r"(?<![\w\]])\[\d+(?:\s*,\s*\d+)*\]")


def leaks_task_format(answer: str) -> bool:
    """A general answer that cites [n] or replies NOT_IN_SOURCES carries the task's format."""
    return NOT_IN_SOURCES in answer or bool(CITATION.search(answer))


def judge_pick(prompt: str, a: str, b: str) -> str:
    from litellm import completion

    judge = f"ollama_chat/{models.JUDGE}"
    response = completion(model=judge, temperature=0, max_tokens=5, **model_extra(judge),
                          messages=[{"role": "user", "content": SIDE_BY_SIDE_PROMPT.format(prompt=prompt, a=a, b=b)}])
    word = re.findall(r"[A-Za-z]+", response.choices[0].message.content or "")
    return {"a": "A", "b": "B"}.get(word[0].lower(), "tie") if word else "tie"


def needed_models() -> list[str]:
    embed = EMBED_MODEL.split("/", 1)[1] if EMBED_MODEL.startswith("ollama") else None
    return list(dict.fromkeys([models.JUDGE, *([embed] if embed else [])]))


def generate_on_gpu(questions, hits, prompts: list[str]) -> dict[str, Any]:
    """Base-model and adapter answers to the questions and the general prompts, with their times."""
    import torch

    models.unload_ollama_models()
    tokenizer, model = models.load_model("fp32", "cuda", adapter=str(ADAPTER))

    def general(prompt: str) -> str:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=GENERAL_MAX_NEW_TOKENS, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def answers(label: str) -> dict[str, Any]:
        print(f"\n{label} answers the {len(questions)} questions ...")
        timed = []
        for number, (question, chunks) in enumerate(zip(questions, hits), start=1):
            started = time.perf_counter()
            answer = models.generate_answer(model, tokenizer, question.question, chunks, MAX_NEW_TOKENS)
            timed.append((answer, time.perf_counter() - started))
            print(f"  {number:>2}/{len(questions)} {timed[-1][1]:5.2f} s  {question.question[:60]}")
        print(f"{label} answers the {len(prompts)} general prompts ...")
        return {"answers": timed, "general": [general(p) for p in prompts]}

    with model.disable_adapter():
        base = answers("Base model")
    adapter = answers("Adapter")
    peak = models.peak_memory_gb()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"base": base, "adapter": adapter, "peak_gpu_memory_gb": peak}


def live() -> int:
    missing = models.missing_ollama_models(needed_models(), OLLAMA_URL)
    if missing is None:
        print(f"Ollama is not running at {OLLAMA_URL}. Start it with `ollama serve` and run this again.")
        return 1
    if missing:
        print("Pull the missing models first:\n" + "\n".join(f"    ollama pull {m}" for m in missing))
        return 1
    problem = models.gpu_problem()
    if problem:
        print(problem)
        return 1

    questions = load_questions()
    prompts = json.loads(GENERAL_PROMPTS.read_text(encoding="utf-8"))
    print(f"Retrieving the top {evaluation.K_ANSWER} chunks for {len(questions)} questions ...")
    hits = evaluation.retrieve(questions)
    on_gpu = generate_on_gpu(questions, hits, prompts)

    print(f"\n{models.JUDGE} answers the {len(questions)} questions ...")
    teacher = []
    for question, chunks in zip(questions, hits):
        started = time.perf_counter()
        teacher.append((generate(question.question, chunks, model=f"ollama_chat/{models.JUDGE}"),
                        time.perf_counter() - started))

    module2 = bootstrap.load_module2_evaluation()
    module2.JUDGE_MODEL = f"ollama_chat/{models.JUDGE}"
    runs = {"base": on_gpu["base"]["answers"], "adapter": on_gpu["adapter"]["answers"], models.JUDGE: teacher}
    report: dict[str, Any] = {"date": date.today().isoformat(), "judge": models.JUDGE,
                              "base_model": models.BASE_MODEL, "adapter": "03-lora/adapter",
                              "peak_gpu_memory_gb": on_gpu["peak_gpu_memory_gb"], "models": {}}
    retrieved_ids = [_ids(chunks) for chunks in hits]
    for name, answers in runs.items():
        print(f"Judging the {name} answers ...")
        rows = evaluation.score_answers(answers, questions, hits, module2.assess)
        report["models"][name] = {"summary": evaluation.summarize(rows), "scores": scores(rows, hits), "rows": rows}
        if name in ("base", "adapter"):
            (HERE / f"outputs-{name}.json").write_text(json.dumps(
                {"model": name, "recorded": report["date"], "rows": rows, "retrieved_ids": retrieved_ids},
                indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n{models.JUDGE} compares the general answers side by side ...")
    general = []
    for prompt, base, adapter in zip(prompts, on_gpu["base"]["general"], on_gpu["adapter"]["general"]):
        first, swapped = judge_pick(prompt, base, adapter), judge_pick(prompt, adapter, base)
        general.append({"prompt": prompt, "base": base, "adapter": adapter, "first_order": first,
                        "swapped_order": swapped, "winner": side_by_side_winner(first, swapped),
                        "base_leaks_format": leaks_task_format(base),
                        "adapter_leaks_format": leaks_task_format(adapter)})
    tally = {k: sum(1 for g in general if g["winner"] == k) for k in ("adapter", "base", "tie")}
    report["general_prompts"] = {"tally": tally,
                                 "format_leaks": {"base": sum(g["base_leaks_format"] for g in general),
                                                  "adapter": sum(g["adapter_leaks_format"] for g in general)},
                                 "rows": general}

    retrieval = {name: {k: data["scores"][k] for k in ("recall_at_5", "hit_rate_at_5")}
                 for name, data in report["models"].items()}
    report["retrieval_identical"] = len({json.dumps(v, sort_keys=True) for v in retrieval.values()}) == 1
    BASELINE_PATH.write_text(json.dumps(make_baseline(report["models"]["adapter"]["scores"], "adapter"),
                                        indent=2) + "\n", encoding="utf-8")

    print_summary(report)
    gate_results = {}
    for name in ("adapter", "base"):
        print(f"\nGate on the {name} run against the adapter's baseline:")
        gate_results[name] = check(HERE / f"outputs-{name}.json")
    report["gate_exit_codes"] = gate_results
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_7.parent)}, {BASELINE_PATH.name}, outputs-base.json, "
          "and outputs-adapter.json")
    return 0


def print_summary(report: dict[str, Any]) -> None:
    names = list(report["models"])
    rows = [("Faithful (of judged)", "summary", "faithful"), ("Cited answers", "summary", "cited_answers"),
            ("Answerable questions refused", "summary", "wrong_refusals"),
            ("Refusal mixed in", "summary", "mixed_refusals"),
            ("Unanswerable refused", "summary", "correct_refusals"),
            ("Starts with a citation", "summary", "starts_with_citation"),
            ("Within three sentences", "summary", "within_three_sentences"),
            ("Format rate", "scores", "format_rate"), ("Recall@5", "scores", "recall_at_5"),
            ("Seconds per answer", "summary", "seconds_per_question")]
    width = max(len(label) for label, _, _ in rows)
    print(f"\n{'':<{width}}  " + "  ".join(f"{n:>12}" for n in names))
    for label, group, key in rows:
        print(f"{label:<{width}}  " + "  ".join(f"{str(report['models'][n][group][key]):>12}" for n in names))
    g = report["general_prompts"]
    print(f"\nGeneral prompts, side by side: adapter wins {g['tally']['adapter']}, base wins "
          f"{g['tally']['base']}, ties {g['tally']['tie']}; task format in general answers: "
          f"base {g['format_leaks']['base']}, adapter {g['format_leaks']['adapter']}")
    print(f"Retrieval metrics identical across the three models: {report['retrieval_identical']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    check_parser = commands.add_parser("check", help="run the gate on recorded outputs; needs no model")
    check_parser.add_argument("outputs", type=Path)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.outputs)
    return live()


if __name__ == "__main__":
    raise SystemExit(main())
