"""Serve the fine-tuned model through Ollama, check it kept its quality, and measure what it costs.

Two ways to serve the adapter:
- merged: merge the adapter into the base weights, convert the result to GGUF with llama.cpp's
  converter (float16), quantize it twice, to Q4_K_M (4-bit) and Q8_0 (8-bit), and create an Ollama
  model from each. Comparing the two shows what each quantization level costs in quality;
- adapter: convert only the adapter to GGUF (float16) and load it with ADAPTER on top of Ollama's
  qwen2.5:1.5b. It is small and shares the base model, but it was trained on full-precision
  weights and is applied to a 4-bit base. (The safetensors adapter does not load in Ollama for this
  model, so it is converted.)

Both Modelfiles set the chat template and the system line of Ollama's qwen2.5:1.5b, which match the
ones the training text used. Both models then answer the 19 questions through Module 2's pipeline,
llama3.1:8b judges them, and the gate from exercise 04 checks them against the adapter's baseline.
Each model, llama3.1:8b included, is loaded alone and measured: load time, memory, and seconds per
answer.

The merged model, the float16 GGUF, and the other intermediate files are written to a temporary
folder (about 7 GB; WORK_DIR chooses its parent) and removed at the end. The Ollama models stay:
    ollama run module7-qwen-cited-q4_k_m
    ollama rm module7-qwen-cited-q4_k_m module7-qwen-cited-q8_0 module7-qwen-cited-adapter

llama.cpp b13075 is needed: its CPU release for `llama-quantize` and its source for the converters.
The exercise prints the download commands when it cannot find them in LLAMA_CPP_DIR (default
~/.cache/ai-engineer-course/llama.cpp-b13075).

Run from the repository root (needs the `fine-tuning` group and Ollama with llama3.1:8b,
qwen2.5:1.5b, and nomic-embed-text; about 10 minutes; the merge runs on the CPU):
    uv run --group fine-tuning module-07-fine-tuning/05-serving/serving.py
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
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
from rag.data import load_questions  # noqa: E402
from rag.embeddings import EMBED_MODEL  # noqa: E402
from rag.pipeline import OLLAMA_URL, generate  # noqa: E402

HERE = Path(__file__).resolve().parent
ADAPTER = MODULE_7 / "03-lora" / "adapter"
RESULTS_PATH = HERE / "results.json"
LLAMA_CPP_TAG = "b13075"
LLAMA_CPP_DIR = Path(os.getenv("LLAMA_CPP_DIR", str(Path.home() / ".cache" / "ai-engineer-course" / f"llama.cpp-{LLAMA_CPP_TAG}")))
WORK_DIR = os.getenv("WORK_DIR")
QUANTIZATIONS = ("Q4_K_M", "Q8_0")
# Exercise 04 capped answers at the same length; without a cap, a looping answer runs until the
# context is full (minutes per answer).
NUM_PREDICT = 200
ADAPTER_MODEL = "module7-qwen-cited-adapter"

SETUP = f"""llama.cpp {LLAMA_CPP_TAG} not found in {LLAMA_CPP_DIR}. Download it:
    mkdir -p {LLAMA_CPP_DIR}/bin {LLAMA_CPP_DIR}/src
    curl -L https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz | tar xz -C {LLAMA_CPP_DIR}/bin
    curl -L https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_CPP_TAG}.tar.gz | tar xz -C {LLAMA_CPP_DIR}/src"""


def modelfile(source: str, template: str, system: str, adapter: str | None = None,
              num_predict: int | None = None) -> str:
    lines = [f"FROM {source}"]
    if adapter:
        lines.append(f"ADAPTER {adapter}")
    lines += [f'TEMPLATE """{template}"""', f'SYSTEM """{system}"""']
    if num_predict:
        lines.append(f"PARAMETER num_predict {num_predict}")
    return "\n".join(lines) + "\n"


def merged_model_name(quantization: str) -> str:
    return f"module7-qwen-cited-{quantization.lower()}"


def gguf_name(quantization: str) -> str:
    return f"model-{quantization.lower()}.gguf"


def repeats_itself(answer: str) -> bool:
    """The same sentence three or more times: the runaway loop a quantized model can fall into."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?\]])\s+", answer) if s.strip()]
    return any(sentences.count(sentence) >= 3 for sentence in set(sentences))


def latency(seconds: list[float]) -> dict[str, float]:
    """Mean, median, and 95th percentile (nearest rank). A few runaway answers move the mean only."""
    ordered = sorted(seconds)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {"mean": round(statistics.fmean(ordered), 2), "median": round(statistics.median(ordered), 2),
            "p95": round(p95, 2)}


def find_tools(root: Path) -> dict[str, Path]:
    """llama.cpp's quantizer and converters, wherever the release and source were unpacked under root."""
    names = {"quantize": "llama-quantize", "convert": "convert_hf_to_gguf.py",
             "convert_lora": "convert_lora_to_gguf.py"}
    found = {key: next(iter(sorted(root.rglob(name))), None) if root.exists() else None
             for key, name in names.items()}
    missing = [names[key] for key, path in found.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)}.\n{SETUP}")
    return found  # type: ignore[return-value]


def memory_gb(processes: dict[str, Any], name: str) -> dict[str, float] | None:
    """Memory of a loaded model from Ollama's /api/ps: in total and on the GPU."""
    for entry in processes.get("models", []):
        if entry["name"] in (name, f"{name}:latest"):
            return {"size_gb": round(entry["size"] / 1e9, 2), "vram_gb": round(entry["size_vram"] / 1e9, 2)}
    return None


def remove_intermediate_files(work: Path) -> float:
    """Delete the work folder and return how many GB it held."""
    size = sum(f.stat().st_size for f in work.rglob("*") if f.is_file())
    shutil.rmtree(work)
    return round(size / 1e9, 3)


def ollama(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(f"{OLLAMA_URL}{path}", data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def run(command: list[str], label: str) -> float:
    print(f"{label} ...", flush=True)
    started = time.perf_counter()
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode != 0:
        print((result.stdout + result.stderr)[-3000:])
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")
    seconds = round(time.perf_counter() - started, 1)
    print(f"  {seconds} s")
    return seconds


def gb(path: Path) -> float:
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else path.stat().st_size
    return round(size / 1e9, 3)


def merge(work: Path) -> float:
    """Merge the adapter into the base weights on the CPU and save the result in float16."""
    import torch

    print("Merging the adapter into the base model (CPU) ...", flush=True)
    started = time.perf_counter()
    tokenizer, model = models.load_model("fp32", "cpu", adapter=str(ADAPTER))
    merged = model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(work / "merged")
    tokenizer.save_pretrained(work / "merged")
    del model, merged
    gc.collect()
    seconds = round(time.perf_counter() - started, 1)
    print(f"  {seconds} s")
    return seconds


def measure(name: str, questions, hits) -> dict[str, Any]:
    """Load the model alone, record load time and memory, then time its answers to the questions."""
    models.unload_ollama_models()
    started = time.perf_counter()
    ollama("/api/generate", {"model": name, "keep_alive": "10m"})
    load_seconds = round(time.perf_counter() - started, 2)
    memory = memory_gb(ollama("/api/ps"), name)
    answers = []
    for question, chunks in zip(questions, hits):
        t0 = time.perf_counter()
        answers.append((generate(question.question, chunks, model=f"ollama_chat/{name}"), time.perf_counter() - t0))
    times = latency([s for _, s in answers])
    repeating = sum(repeats_itself(answer) for answer, _ in answers)
    print(f"  {name:<28} load {load_seconds:5.2f} s  memory {memory}  seconds per answer {times}  "
          f"repeating answers {repeating}")
    return {"load_seconds": load_seconds, "memory": memory, "seconds_per_answer": times,
            "repeating_answers": repeating, "answers": answers}


def load_exercise_04():
    spec = importlib.util.spec_from_file_location("evaluating", MODULE_7 / "04-evaluating" / "evaluating.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    needed = [models.JUDGE, models.OLLAMA_BASE_MODEL]
    if EMBED_MODEL.startswith("ollama"):
        needed.append(EMBED_MODEL.split("/", 1)[1])
    missing = models.missing_ollama_models(needed, OLLAMA_URL)
    if missing is None:
        print(f"Ollama is not running at {OLLAMA_URL}. Start it with `ollama serve` and run this again.")
        return 1
    if missing:
        print("Pull the missing models first:\n" + "\n".join(f"    ollama pull {m}" for m in missing))
        return 1
    try:
        tools = find_tools(LLAMA_CPP_DIR)
    except FileNotFoundError as error:
        print(error)
        return 1

    from huggingface_hub import snapshot_download

    questions = load_questions()
    print(f"Retrieving the top {evaluation.K_ANSWER} chunks for {len(questions)} questions ...")
    hits = evaluation.retrieve(questions)
    shown = ollama("/api/show", {"model": models.OLLAMA_BASE_MODEL})
    template, system = shown["template"], shown.get("system", "")

    work = Path(tempfile.mkdtemp(prefix="module7-serving-", dir=WORK_DIR))
    steps: dict[str, float] = {}
    sizes: dict[str, float] = {}
    try:
        steps["merge"] = merge(work)
        sizes["merged_f16_gb"] = gb(work / "merged")
        f16, adapter_gguf = work / "model-f16.gguf", work / "adapter-f16.gguf"
        steps["convert_to_gguf"] = run([sys.executable, tools["convert"], work / "merged", "--outtype", "f16",
                                        "--outfile", f16], "Converting the merged model to GGUF (float16)")
        for quantization in QUANTIZATIONS:
            steps[f"quantize_{quantization.lower()}"] = run(
                [tools["quantize"], f16, work / gguf_name(quantization), quantization], f"Quantizing to {quantization}")
        base_config = snapshot_download(models.BASE_MODEL, allow_patterns=["*.json"])
        steps["convert_adapter"] = run([sys.executable, tools["convert_lora"], ADAPTER, "--base", base_config,
                                        "--outtype", "f16", "--outfile", adapter_gguf],
                                       "Converting the adapter to GGUF (float16)")
        sizes.update({"gguf_f16_gb": gb(f16),
                      **{f"gguf_{q.lower()}_gb": gb(work / gguf_name(q)) for q in QUANTIZATIONS},
                      "adapter_gguf_mb": round(gb(adapter_gguf) * 1000, 1),
                      "adapter_safetensors_mb": round(gb(ADAPTER / "adapter_model.safetensors") * 1000, 1)})
        (work / "Modelfile.adapter").write_text(modelfile(models.OLLAMA_BASE_MODEL, template, system, str(adapter_gguf),
                                                          num_predict=NUM_PREDICT))
        for quantization in QUANTIZATIONS:
            name = merged_model_name(quantization)
            path = work / f"Modelfile.{quantization.lower()}"
            path.write_text(modelfile(str(work / gguf_name(quantization)), template, system, num_predict=NUM_PREDICT))
            steps[f"ollama_create_{quantization.lower()}"] = run(["ollama", "create", name, "-f", path],
                                                                f"Creating the Ollama model {name}")
        steps["ollama_create_adapter"] = run(["ollama", "create", ADAPTER_MODEL, "-f", work / "Modelfile.adapter"],
                                             f"Creating the Ollama model {ADAPTER_MODEL}")
    finally:
        removed = remove_intermediate_files(work)
        print(f"Removed {removed} GB of intermediate files from {work}")

    print("\nLoading each model alone and answering the questions:")
    served = [*(merged_model_name(q) for q in QUANTIZATIONS), ADAPTER_MODEL]
    measured = {name: measure(name, questions, hits) for name in (*served, models.JUDGE)}

    exercise_04 = load_exercise_04()
    module2 = bootstrap.load_module2_evaluation()
    module2.JUDGE_MODEL = f"ollama_chat/{models.JUDGE}"
    retrieved_ids = [[c.id for c in chunks] for chunks in hits]
    quality: dict[str, Any] = {}
    gate_exit_codes: dict[str, int] = {}
    for name in served:
        print(f"Judging the {name} answers ...")
        rows = evaluation.score_answers(measured[name]["answers"], questions, hits, module2.assess)
        quality[name] = {"summary": evaluation.summarize(rows), "scores": exercise_04.scores(rows, hits), "rows": rows}
        outputs = HERE / f"outputs-{name}.json"
        outputs.write_text(json.dumps({"model": name, "recorded": date.today().isoformat(), "rows": rows,
                                       "retrieved_ids": retrieved_ids}, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
        print(f"\nGate on {name} against the adapter's baseline (exercise 04):")
        gate_exit_codes[name] = exercise_04.check(outputs)

    answered = all(answer.strip() for name in served for answer, _ in measured[name]["answers"])
    fp32 = json.loads((MODULE_7 / "04-evaluating" / "results.json").read_text())["models"]["adapter"]["summary"]
    report = {
        "date": date.today().isoformat(), "llama_cpp": LLAMA_CPP_TAG, "quantizations": list(QUANTIZATIONS),
        "num_predict": NUM_PREDICT,
        "steps_seconds": steps, "sizes": sizes, "intermediate_files_removed_gb": removed,
        "work_folder_removed": not work.exists(), "all_answers_non_empty": answered,
        "serving": {name: {k: v for k, v in m.items() if k != "answers"} for name, m in measured.items()},
        "quality": quality, "adapter_fp32_from_exercise_04": fp32, "gate_exit_codes": gate_exit_codes,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    columns = {"fp32 (ex. 04)": fp32, **{f"merged {q}": quality[merged_model_name(q)]["summary"] for q in QUANTIZATIONS},
               "adapter on Q4": quality[ADAPTER_MODEL]["summary"]}
    print("\n" + " " * 24 + "".join(f"{label:>16}" for label in columns))
    for label, key in [("Faithful", "faithful"), ("Cited answers", "cited_answers"), ("Wrong refusals", "wrong_refusals"),
                       ("Mixed refusals", "mixed_refusals"), ("Within three sentences", "within_three_sentences"),
                       ("Format rate", "format_rate")]:
        print(f"{label:<24}" + "".join(f"{str(summary[key]):>16}" for summary in columns.values()))
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_7.parent)} and the outputs files")
    return 0 if answered and not work.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
