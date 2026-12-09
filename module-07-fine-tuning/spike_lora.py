"""Module 7 spike (task 1.1), training part: a few LoRA steps on the pairs from `spike.py datagen`.

Measures trainable parameters, peak GPU memory, and time per step for one precision, and can
save the merged model for the GGUF conversion check. Needs the fine-tuning dependency group:
    uv run --group fine-tuning module-07-fine-tuning/spike_lora.py
    PRECISION=fp16 uv run --group fine-tuning module-07-fine-tuning/spike_lora.py
    PRECISION=nf4 uv run --group fine-tuning module-07-fine-tuning/spike_lora.py
    DEVICE=cpu STEPS=1 uv run --group fine-tuning module-07-fine-tuning/spike_lora.py
    ADAPTER_TO=/some/folder uv run --group fine-tuning module-07-fine-tuning/spike_lora.py
    MERGE_TO=/some/folder uv run --group fine-tuning module-07-fine-tuning/spike_lora.py

PRECISION: fp32 (default), fp16 (mixed precision), or nf4 (QLoRA, 4-bit base weights).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "spike-results.json"
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
PRECISION = os.getenv("PRECISION", "fp32")
DEVICE = os.getenv("DEVICE", "cuda")
STEPS = int(os.getenv("STEPS", "10"))
MERGE_TO = os.getenv("MERGE_TO")
ADAPTER_TO = os.getenv("ADAPTER_TO")
BATCH = int(os.getenv("BATCH", "1"))
CHECKPOINTING = os.getenv("CHECKPOINTING", "1") == "1"


class StepTimer(TrainerCallback):
    def __init__(self) -> None:
        self.times: list[float] = []
        self.losses: list[float] = []
        self._start = 0.0

    def on_step_begin(self, args, state, control, **kwargs):
        self._start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        self.times.append(time.perf_counter() - self._start)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append(round(logs["loss"], 4))


def dataset() -> Dataset:
    pairs = json.loads(RESULTS.read_text())["datagen"]["pairs_detail"]
    return Dataset.from_list([
        {"prompt": p["messages"][:-1], "completion": p["messages"][-1:]} for p in pairs
    ])


def main() -> int:
    # transformers 5 swaps in Hub kernels by default; they reject Pascal (sm_61), so keep its own layers.
    load_kwargs: dict = {"dtype": torch.float32, "use_kernels": False}
    if PRECISION == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
    if DEVICE == "cpu":
        load_kwargs["device_map"] = {"": "cpu"}
    else:
        load_kwargs["device_map"] = {"": 0}
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kwargs)
    load_seconds = time.perf_counter() - t0

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(
        output_dir=str(Path(os.getenv("TMPDIR", "/tmp")) / "module7-spike-lora"),
        max_steps=STEPS, per_device_train_batch_size=BATCH, gradient_accumulation_steps=max(1, 2 // BATCH),
        learning_rate=2e-4, logging_steps=1, save_strategy="no", report_to=[],
        fp16=PRECISION == "fp16", bf16=False, use_cpu=DEVICE == "cpu",
        gradient_checkpointing=CHECKPOINTING, max_length=2048,
    )
    timer = StepTimer()
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset(),
                         processing_class=tokenizer, peft_config=lora, callbacks=[timer])
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    trainer.train()

    steady = timer.times[1:] or timer.times
    report = {
        "base_model": BASE_MODEL, "precision": PRECISION, "device": DEVICE, "steps": STEPS,
        "batch": BATCH, "gradient_checkpointing": CHECKPOINTING,
        "load_seconds": round(load_seconds, 1),
        "trainable_parameters": trainable, "total_parameters": total,
        "trainable_share": round(trainable / total, 5),
        "seconds_per_step": round(sum(steady) / len(steady), 3),
        "first_step_seconds": round(timer.times[0], 3),
        "losses": timer.losses,
        "loss_is_finite": all(loss == loss and loss != float("inf") for loss in timer.losses),
    }
    if DEVICE == "cuda":
        report["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(json.dumps(report, indent=2))

    results = json.loads(RESULTS.read_text())
    results.setdefault("lora", {})[f"{PRECISION}-{DEVICE}"] = report
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    if ADAPTER_TO:
        trainer.model.save_pretrained(ADAPTER_TO)
        print(f"adapter saved to {ADAPTER_TO}")
    if MERGE_TO:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(MERGE_TO)
        tokenizer.save_pretrained(MERGE_TO)
        print(f"merged model saved to {MERGE_TO}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
