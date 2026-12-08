"""Exercise 01 stops with a clear message when Ollama or a model it needs is missing."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import models  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "when_to_fine_tune", MODULE_7 / "01-when-to-fine-tune" / "when_to_fine_tune.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)


class _Tags(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        assert self.path == "/api/tags"
        payload = json.dumps({"models": [{"name": "llama3.1:8b"}, {"name": "nomic-embed-text:latest"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_missing_ollama_models_names_the_ones_not_pulled():
    server = HTTPServer(("127.0.0.1", 0), _Tags)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        assert models.missing_ollama_models(["qwen2.5:1.5b", "llama3.1:8b"], url) == ["qwen2.5:1.5b"]
    finally:
        server.shutdown()


def test_missing_ollama_models_when_ollama_is_not_running():
    assert models.missing_ollama_models(["qwen2.5:1.5b"], "http://127.0.0.1:9") is None


def test_exits_1_with_instructions_when_a_model_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(exercise.models, "missing_ollama_models", lambda names, url=None: ["qwen2.5:1.5b"])
    assert exercise.main() == 1
    assert "ollama pull qwen2.5:1.5b" in capsys.readouterr().out


def test_exits_1_when_ollama_is_not_running(monkeypatch, capsys):
    monkeypatch.setattr(exercise.models, "missing_ollama_models", lambda names, url=None: None)
    assert exercise.main() == 1
    assert "Ollama is not running" in capsys.readouterr().out
