"""The models Module 7 uses, and shared code to load, prompt, and run the base model.

Settings come from the spike (see the README):
- `Qwen/Qwen2.5-1.5B-Instruct` is the base model: ungated, Apache-2.0, and it fits LoRA training in
  float32 on an 11 GB GPU. `qwen2.5:1.5b` is the same model in Ollama.
- `llama3.1:8b` writes the training set and judges answers.
- float32 trains the adapter. float16 (mixed precision) and NF4 (4-bit, QLoRA) are offered for
  exercise 03's comparison: on a Pascal GPU float16 was slower and saved no memory, and NF4 cut peak
  memory to a third at a third more time.

torch, transformers, and peft are imported inside the functions that need them: they come from the
`fine-tuning` dependency group, and the tests that need no model run without it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any

import bootstrap  # noqa: F401  (puts Module 2 on the path)
from rag.pipeline import OLLAMA_URL, build_messages

if TYPE_CHECKING:
    from rag.data import Chunk

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
OLLAMA_BASE_MODEL = "qwen2.5:1.5b"
TEACHER = "llama3.1:8b"
JUDGE = "llama3.1:8b"

PRECISIONS = ("fp32", "fp16", "nf4")
DEVICES = ("cuda", "cpu")
LORA_SETTINGS: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def check_settings(precision: str, device: str) -> None:
    """Raise ValueError for a precision or device this module does not support."""
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}: use one of {', '.join(PRECISIONS)}.")
    if device not in DEVICES:
        raise ValueError(f"Unknown device {device!r}: use one of {', '.join(DEVICES)}.")
    if precision == "nf4" and device == "cpu":
        raise ValueError("nf4 needs a CUDA GPU (bitsandbytes); use fp32 on the CPU.")
    if precision == "fp16" and device == "cpu":
        raise ValueError("fp16 mixed precision needs a CUDA GPU; use fp32 on the CPU.")


def _runs_on(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """True if the build has kernels the GPU can run: compiled code for the same major version and
    an equal or lower minor version (sm_XY), or PTX it can compile for an equal or lower one (compute_XY)."""
    major, minor = capability
    for arch in arch_list:
        kind, _, number = arch.partition("_")
        if not number.isdigit() or len(number) < 2:
            continue
        arch_major, arch_minor = int(number[:-1]), int(number[-1])
        if kind == "sm" and arch_major == major and arch_minor <= minor:
            return True
        if kind == "compute" and (arch_major, arch_minor) <= (major, minor):
            return True
    return False


def gpu_problem(
    available: bool | None = None,
    capability: tuple[int, int] | None = None,
    arch_list: list[str] | None = None,
) -> str | None:
    """Explain why PyTorch cannot train on this GPU, or return None. The arguments default to what
    the installed PyTorch reports."""
    if available is None:
        import torch

        available = torch.cuda.is_available()
        if available:
            capability = torch.cuda.get_device_capability(0)
            arch_list = torch.cuda.get_arch_list()
    if not available:
        return ("No CUDA GPU is available to PyTorch. Training needs an NVIDIA GPU; "
                "set DEVICE=cpu to train on the CPU instead (about 65 s per step).")
    if capability is not None and not _runs_on(capability, arch_list or []):
        sm = f"sm_{capability[0]}{capability[1]}"
        return (f"This PyTorch build has no kernels for your GPU ({sm}); it was built for "
                f"{', '.join(arch_list or [])}. Install the CUDA 12.6 build (cu126) as the README describes.")
    return None


def loaded_ollama_models(url: str = OLLAMA_URL) -> list[str]:
    """Names of the models Ollama has in memory, or [] when Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{url}/api/ps", timeout=2) as response:
            return [m["name"] for m in json.load(response).get("models", [])]
    except (urllib.error.URLError, OSError):
        return []


def missing_ollama_models(names: list[str], url: str = OLLAMA_URL) -> list[str] | None:
    """The names Ollama has not pulled, or None when Ollama is not running. A name without a tag
    matches its `:latest`."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=2) as response:
            pulled = {m["name"] for m in json.load(response).get("models", [])}
    except (urllib.error.URLError, OSError):
        return None
    return [n for n in names if n not in pulled and f"{n}:latest" not in pulled]


def unload_ollama_models(url: str = OLLAMA_URL) -> list[str]:
    """Ask Ollama to free every loaded model, and return their names. A loaded Ollama model takes GPU
    memory that training needs: with `llama3.1:8b` loaded, float32 training runs out of memory."""
    names = loaded_ollama_models(url)
    for name in names:
        body = json.dumps({"model": name, "keep_alive": 0}).encode()
        request = urllib.request.Request(f"{url}/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    return names


def prompt_text(tokenizer: Any, question: str, chunks: list[Chunk]) -> str:
    """Module 2's prompt in the base model's chat template, ending where the answer starts. Training
    and evaluation both use it, so the fine-tuned model sees the prompt it will be asked."""
    return tokenizer.apply_chat_template(build_messages(question, chunks), tokenize=False,
                                         add_generation_prompt=True)


def load_settings(precision: str, device: str) -> dict[str, Any]:
    """Keyword arguments for `AutoModelForCausalLM.from_pretrained`. fp16 loads float32 weights too:
    the trainer's mixed precision (`fp16=True`) runs the forward pass in float16."""
    import torch

    check_settings(precision, device)
    # transformers 5 swaps in Hub kernels by default; they reject Pascal GPUs (sm_61).
    settings: dict[str, Any] = {"dtype": torch.float32, "use_kernels": False,
                                "device_map": {"": 0 if device == "cuda" else "cpu"}}
    if precision == "nf4":
        from transformers import BitsAndBytesConfig

        settings["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
    return settings


def load_model(precision: str = "fp32", device: str = "cuda", adapter: str | None = None) -> tuple[Any, Any]:
    """Return the tokenizer and the base model, with a LoRA adapter on top when `adapter` is a path."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_settings(precision, device)
    if device == "cuda":
        problem = gpu_problem()
        if problem:
            raise RuntimeError(problem)
        torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_settings(precision, device))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def generate_answer(model: Any, tokenizer: Any, question: str, chunks: list[Chunk],
                    max_new_tokens: int = 200) -> str:
    """Answer with greedy decoding, the transformers equivalent of Module 2's temperature 0."""
    import torch

    inputs = tokenizer(prompt_text(tokenizer, question, chunks), return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def peak_memory_gb() -> float | None:
    """Peak GPU memory PyTorch allocated since the last reset, in GB; None without a GPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)
