"""Train a LoRA adapter on the training set, watch it overfit, and keep the best checkpoint.

The base model (Qwen2.5-1.5B-Instruct) stays frozen; LoRA adds small trainable matrices to every
attention and MLP projection (r 16, alpha 32). `trl`'s SFTTrainer computes the loss on the answer
tokens only: each example is the prompt the evaluation sends (Module 2's prompt in the chat template)
and llama3.1:8b's answer as the completion.

Training runs for EPOCHS epochs, past the lowest validation loss on purpose, and evaluates the 17
validation examples every EVAL_EVERY steps. A checkpoint is saved at each evaluation, and the trainer
reloads the one with the lowest validation loss at the end. The script then evaluates that model again
and exits 1 unless its loss is the lowest on the curve.

Writes, next to this file:
- adapter/: the kept adapter (about 74 MB; committed, so exercises 04 and 05 run without training);
- results.json: trainable parameters, peak GPU memory, time per epoch, the loss curves, and the
  overfitting report;
- loss-curves.svg: training and validation loss per step, with the kept checkpoint marked.

Settings from the spike: float32, batch 1 with 2-step gradient accumulation, and gradient
checkpointing (without it, batch 2 runs out of memory on an 11 GB GPU). Ollama's loaded models are
unloaded first, because they hold the GPU memory training needs.

Run from the repository root (needs an NVIDIA GPU with about 7 GB free and the `fine-tuning` group;
about 20 minutes on a GTX 1080 Ti):
    uv run --group fine-tuning module-07-fine-tuning/03-lora/lora.py
    EPOCHS=1 OUTPUT_DIR=/tmp/lora uv run --group fine-tuning module-07-fine-tuning/03-lora/lora.py

Compare precisions on the same few steps (records only timing and memory in results.json):
    STEPS=20 PRECISION=fp32 uv run --group fine-tuning module-07-fine-tuning/03-lora/lora.py
    STEPS=20 PRECISION=fp16 uv run --group fine-tuning module-07-fine-tuning/03-lora/lora.py
    STEPS=20 PRECISION=nf4 uv run --group fine-tuning module-07-fine-tuning/03-lora/lora.py

Without a GPU, DEVICE=cpu trains in float32 at about 65 s per step (several hours for a full run).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import models  # noqa: E402

HERE = Path(__file__).resolve().parent
TRAINING_SET = MODULE_7 / "02-training-set"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(HERE)))
PRECISION = os.getenv("PRECISION", "fp32")
DEVICE = os.getenv("DEVICE", "cuda")
EPOCHS = float(os.getenv("EPOCHS", "5"))
EVAL_EVERY = int(os.getenv("EVAL_EVERY", "25"))
STEPS = int(os.getenv("STEPS", "0"))  # > 0: a short timing run to compare precisions
LEARNING_RATE = 2e-4
BATCH, ACCUMULATION = 1, 2
SEED = 0


def to_example(row: dict[str, Any]) -> dict[str, Any]:
    """A training example in trl's prompt-completion form, so the loss covers the answer only.
    Exercise 02 stores the whole conversation, answer included; the prompt is everything before it."""
    prompt = [m for m in row["messages"] if m["role"] != "assistant"]
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": row["answer"]}]}


def read_set(name: str) -> list[dict[str, Any]]:
    with (TRAINING_SET / name).open(encoding="utf-8") as lines:
        return [to_example(json.loads(line)) for line in lines if line.strip()]


def curves(history: list[dict[str, Any]]) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Training and validation loss per step, from the trainer's log history."""
    train = [(entry["step"], entry["loss"]) for entry in history if "loss" in entry]
    validation = [(entry["step"], entry["eval_loss"]) for entry in history if "eval_loss" in entry]
    return train, validation


def best_point(validation: list[tuple[int, float]]) -> tuple[int, float]:
    """The step with the lowest validation loss; the earliest one on a tie, as the trainer keeps it."""
    return min(validation, key=lambda point: (point[1], point[0]))


def overfitting(validation: list[tuple[int, float]]) -> dict[str, Any]:
    best_step, best_loss = best_point(validation)
    final_step, final_loss = validation[-1]
    return {"best_step": best_step, "best_loss": round(best_loss, 4), "final_step": final_step,
            "final_loss": round(final_loss, 4), "rise": round(final_loss - best_loss, 4),
            "overfit": final_loss > best_loss}


def loss_svg(train: list[tuple[int, float]], validation: list[tuple[int, float]], best_step: int,
             width: int = 640, height: int = 320) -> str:
    """A line chart of both curves, with a vertical line at the kept checkpoint. No plotting library."""
    left, right, top, bottom = 50, 20, 20, 40
    points = train + validation
    max_step = max(step for step, _ in points)
    low, high = min(loss for _, loss in points), max(loss for _, loss in points)
    span = (high - low) or 1.0

    def x(step: float) -> float:
        return left + (width - left - right) * step / max_step

    def y(loss: float) -> float:
        return top + (height - top - bottom) * (high - loss) / span

    def line(curve: list[tuple[int, float]], colour: str) -> str:
        coordinates = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in curve)
        return f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{coordinates}"/>'

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#888"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#888"/>',
        f'<text x="{left}" y="{height - 10}">step 0</text>',
        f'<text x="{width - right}" y="{height - 10}" text-anchor="end">step {max_step}</text>',
        f'<text x="{left - 6}" y="{top + 4}" text-anchor="end">{high:.2f}</text>',
        f'<text x="{left - 6}" y="{height - bottom}" text-anchor="end">{low:.2f}</text>',
        f'<line data-best-step="{best_step}" x1="{x(best_step):.1f}" y1="{top}" x2="{x(best_step):.1f}" '
        f'y2="{height - bottom}" stroke="#2a7" stroke-dasharray="4 3"/>',
        line(train, "#36c"),
        line(validation, "#c33"),
        f'<text x="{width - right}" y="{top + 12}" text-anchor="end" fill="#36c">training loss</text>',
        f'<text x="{width - right}" y="{top + 28}" text-anchor="end" fill="#c33">validation loss</text>',
        f'<text x="{x(best_step) + 4:.1f}" y="{height - bottom - 6}" fill="#2a7">kept: step {best_step}</text>',
        "</svg>",
    ]) + "\n"


def save_results(update: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results.update(update)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_adapter(model, folder: Path) -> None:
    """Save the adapter's weights and config, without the empty model card PEFT writes beside them."""
    model.save_pretrained(folder)
    (Path(folder) / "README.md").unlink(missing_ok=True)


def main() -> int:
    try:
        models.check_settings(PRECISION, DEVICE)
    except ValueError as error:
        print(error)
        return 1
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    class Timer(TrainerCallback):
        def __init__(self) -> None:
            self.epochs: list[float] = []
            self.steps: list[float] = []
            self._epoch = self._step = 0.0

        def on_epoch_begin(self, args, state, control, **kwargs):
            self._epoch = time.perf_counter()

        def on_epoch_end(self, args, state, control, **kwargs):
            self.epochs.append(round(time.perf_counter() - self._epoch, 1))

        def on_step_begin(self, args, state, control, **kwargs):
            self._step = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            self.steps.append(time.perf_counter() - self._step)

    unloaded = models.unload_ollama_models()
    if unloaded:
        print(f"Unloaded from Ollama to free GPU memory: {', '.join(unloaded)}")
    set_seed(SEED)
    try:
        tokenizer, model = models.load_model(PRECISION, DEVICE)
    except RuntimeError as error:
        print(error)
        return 1
    train_set, validation_set = read_set("train.jsonl"), read_set("validation.jsonl")
    print(f"{len(train_set)} training and {len(validation_set)} validation examples; precision {PRECISION}")

    timing_run = STEPS > 0
    checkpoints = tempfile.mkdtemp(prefix="module7-lora-")
    config = SFTConfig(
        output_dir=checkpoints, seed=SEED, report_to=[],
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=1,
        gradient_accumulation_steps=ACCUMULATION, learning_rate=LEARNING_RATE,
        gradient_checkpointing=True, max_length=2048, fp16=PRECISION == "fp16", bf16=False,
        use_cpu=DEVICE == "cpu", logging_steps=5,
        **({"max_steps": STEPS, "save_strategy": "no", "eval_strategy": "no"} if timing_run else {
            "num_train_epochs": EPOCHS, "eval_strategy": "steps", "eval_steps": EVAL_EVERY,
            "save_strategy": "steps", "save_steps": EVAL_EVERY, "save_total_limit": 2,
            "load_best_model_at_end": True, "metric_for_best_model": "eval_loss", "greater_is_better": False}),
    )
    timer = Timer()
    trainer = SFTTrainer(
        model=model, args=config, processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_set),
        eval_dataset=None if timing_run else Dataset.from_list(validation_set),
        peft_config=LoraConfig(task_type="CAUSAL_LM", **models.LORA_SETTINGS), callbacks=[timer],
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"Trainable parameters: {trainable:,} of {total:,} ({trainable / total:.2%})")

    started = time.perf_counter()
    trainer.train()
    seconds = round(time.perf_counter() - started, 1)
    peak = models.peak_memory_gb()
    steady = timer.steps[1:] or timer.steps
    seconds_per_step = round(sum(steady) / len(steady), 2)
    print(f"Trained {trainer.state.global_step} steps in {seconds} s ({seconds_per_step} s per step); "
          f"peak GPU memory {peak} GB")

    measured = {"precision": PRECISION, "device": DEVICE, "steps": trainer.state.global_step,
                "seconds_per_step": seconds_per_step, "peak_gpu_memory_gb": peak,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None}
    if timing_run:
        path = OUTPUT_DIR / "results.json"
        comparison = json.loads(path.read_text(encoding="utf-8")).get("precision_comparison", {}) if path.exists() else {}
        comparison[PRECISION] = measured
        save_results({"precision_comparison": comparison})
        return 0

    train, validation = curves(trainer.state.log_history)
    report = overfitting(validation)
    kept_loss = trainer.evaluate()["eval_loss"]
    kept_is_best = abs(kept_loss - report["best_loss"]) < 1e-3
    print("\nValidation loss by step:")
    for step, loss in validation:
        marker = "  <- kept" if step == report["best_step"] else ""
        print(f"  step {step:>4}  {loss:.4f}{marker}")
    print(f"Overfitting: validation loss rose {report['rise']} from step {report['best_step']} "
          f"to step {report['final_step']}" if report["overfit"] else "No overfitting: the last step was the best.")
    print(f"Kept checkpoint re-evaluated: {kept_loss:.4f} (lowest on the curve: {report['best_loss']})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_adapter(trainer.model, OUTPUT_DIR / "adapter")
    (OUTPUT_DIR / "loss-curves.svg").write_text(loss_svg(train, validation, report["best_step"]), encoding="utf-8")
    save_results({
        "date": date.today().isoformat(), "base_model": models.BASE_MODEL, "seed": SEED,
        "settings": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE, "batch": BATCH,
                     "gradient_accumulation": ACCUMULATION, "eval_every": EVAL_EVERY,
                     "gradient_checkpointing": True, **models.LORA_SETTINGS},
        "examples": {"train": len(train_set), "validation": len(validation_set)},
        "trainable_parameters": trainable, "total_parameters": total,
        "trainable_share": round(trainable / total, 5),
        "training": {**measured, "seconds": seconds, "seconds_per_epoch": timer.epochs},
        "curves": {"train": train, "validation": validation},
        "overfitting": report,
        "kept_checkpoint": {"step": report["best_step"], "validation_loss": round(kept_loss, 4),
                            "is_lowest": kept_is_best},
    })
    print(f"Wrote {OUTPUT_DIR / 'adapter'}, results.json, and loss-curves.svg")
    return 0 if kept_is_best else 1


if __name__ == "__main__":
    raise SystemExit(main())
