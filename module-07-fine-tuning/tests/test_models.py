"""Shared settings and helpers for loading, training, and serving the base model."""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import models  # noqa: E402


def test_names_the_models_chosen_at_the_spike():
    assert models.BASE_MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    assert models.OLLAMA_BASE_MODEL == "qwen2.5:1.5b"
    assert models.TEACHER == models.JUDGE == "llama3.1:8b"


def test_lora_settings_target_every_projection():
    assert models.LORA_SETTINGS["r"] == 16
    assert models.LORA_SETTINGS["lora_alpha"] == 32
    assert set(models.LORA_SETTINGS["target_modules"]) == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@pytest.mark.parametrize("precision", ["bf16", "int8", ""])
def test_rejects_an_unknown_precision(precision):
    with pytest.raises(ValueError, match="precision"):
        models.check_settings(precision, "cuda")


def test_rejects_an_unknown_device():
    with pytest.raises(ValueError, match="device"):
        models.check_settings("fp32", "mps")


@pytest.mark.parametrize("precision", ["nf4", "fp16"])
def test_rejects_gpu_only_precisions_on_cpu(precision):
    with pytest.raises(ValueError, match=precision):
        models.check_settings(precision, "cpu")


def test_accepts_the_supported_settings():
    for precision, device in [("fp32", "cuda"), ("fp16", "cuda"), ("nf4", "cuda"), ("fp32", "cpu")]:
        models.check_settings(precision, device)


def test_gpu_problem_without_a_gpu():
    message = models.gpu_problem(available=False, capability=None, arch_list=[])
    assert "No CUDA GPU" in message and "DEVICE=cpu" in message


def test_gpu_problem_when_the_build_lacks_the_gpu_architecture():
    # The CUDA 12.8 build on a GTX 1080 Ti: "no kernel image is available" at the first kernel.
    message = models.gpu_problem(available=True, capability=(6, 1), arch_list=["sm_75", "sm_80", "sm_90"])
    assert "sm_61" in message and "cu126" in message


def test_no_gpu_problem_when_the_build_covers_the_gpu():
    assert models.gpu_problem(available=True, capability=(6, 1), arch_list=["sm_50", "sm_60", "sm_70"]) is None
    assert models.gpu_problem(available=True, capability=(8, 9), arch_list=["sm_80", "sm_90"]) is None


class _FakeOllama(BaseHTTPRequestHandler):
    loaded = ["llama3.1:8b", "nomic-embed-text:latest"]
    unloaded: list[str] = []

    def do_GET(self):  # noqa: N802
        assert self.path == "/api/ps"
        self._reply({"models": [{"name": name} for name in self.loaded]})

    def do_POST(self):  # noqa: N802
        assert self.path == "/api/generate"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["keep_alive"] == 0
        type(self).unloaded.append(body["model"])
        self._reply({"done": True})

    def _reply(self, data):
        payload = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_unloads_every_loaded_ollama_model():
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        assert models.unload_ollama_models(url) == ["llama3.1:8b", "nomic-embed-text:latest"]
        assert _FakeOllama.unloaded == ["llama3.1:8b", "nomic-embed-text:latest"]
    finally:
        server.shutdown()


def test_unloading_is_skipped_when_ollama_is_not_running():
    assert models.unload_ollama_models("http://127.0.0.1:9") == []


def test_prompt_is_module_2s_prompt_in_the_base_models_chat_template():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from rag.data import load_corpus

    try:
        tokenizer = AutoTokenizer.from_pretrained(models.BASE_MODEL, local_files_only=True)
    except OSError:
        pytest.skip("the base model's tokenizer is not downloaded")
    chunks = load_corpus()[:2]
    text = models.prompt_text(tokenizer, "What is a token?", chunks)

    assert "Question: What is a token?" in text
    assert "End each sentence with the number of the source it comes from" in text
    assert text.startswith("<|im_start|>system\n")
    assert text.endswith("<|im_start|>assistant\n")


@pytest.mark.skipif(os.getenv("RUN_GPU_TESTS") != "1", reason="downloads 2.9 GB and needs a GPU; set RUN_GPU_TESTS=1")
def test_loads_the_base_model_and_answers_greedily():
    from rag.data import load_corpus

    tokenizer, model = models.load_model("fp32", "cuda")
    chunks = [c for c in load_corpus() if "token" in c.text.lower()][:2]
    first = models.generate_answer(model, tokenizer, "What is a token?", chunks, max_new_tokens=40)
    second = models.generate_answer(model, tokenizer, "What is a token?", chunks, max_new_tokens=40)

    assert first and first == second
    assert models.peak_memory_gb() > 1
