"""List the models installed in Ollama, then time the same prompt cold and warm.

Run (Ollama only):   uv run module-00-foundations/05-local-models-with-ollama/local_models.py
Compare models:      MODELS=llama3.2,qwen2.5 uv run module-00-foundations/05-local-models-with-ollama/local_models.py
"""

import json
import os
import sys
import time
import urllib.request

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODELS = [name.strip() for name in os.getenv("MODELS", "llama3.2").split(",") if name.strip()]
PROMPT = os.getenv("PROMPT", "Explain in two sentences why a cache speeds up a web app.")


def ollama_api(path: str, body: dict | None = None) -> dict:
    """Call Ollama's native REST API (not the OpenAI-compatible one)."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{OLLAMA_URL}{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def timed_run(model: str) -> tuple[float, float, int]:
    """Return (seconds to first token, total seconds, output tokens) for one streamed answer."""
    start = time.perf_counter()
    first_token_at = None
    output_tokens = 0
    stream = completion(
        model=f"ollama_chat/{model}",
        messages=[{"role": "user", "content": PROMPT}],
        api_base=OLLAMA_URL,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if first_token_at is None and chunk.choices and chunk.choices[0].delta.content:
            first_token_at = time.perf_counter()
        usage = getattr(chunk, "usage", None)
        if usage:
            output_tokens = usage.completion_tokens
    end = time.perf_counter()
    return (first_token_at or end) - start, end - start, output_tokens


def main() -> int:
    try:
        installed = ollama_api("/api/tags")["models"]
    except Exception as error:
        print(f"Cannot reach Ollama at {OLLAMA_URL}: {error}\nStart it with: ollama serve", file=sys.stderr)
        return 1

    print(f"Installed in Ollama at {OLLAMA_URL}:")
    for item in installed:
        details = item.get("details", {})
        size_gb = item["size"] / 1e9
        print(f"  {item['name']:<28} {size_gb:5.1f} GB  {details.get('parameter_size', '?'):>6}  {details.get('quantization_level', '')}")

    installed_names = {item["name"] for item in installed} | {item["name"].removesuffix(":latest") for item in installed}
    print(f"\nPrompt: {PROMPT}\n")
    for model in MODELS:
        if model not in installed_names:
            print(f"  {model}: not installed. Run: ollama pull {model}")
            continue
        try:
            # keep_alive=0 unloads the model, so the first run below includes loading it into memory.
            ollama_api("/api/generate", {"model": model, "keep_alive": 0})
            for label in ("cold", "warm"):
                first, total, tokens = timed_run(model)
                rate = tokens / total if total else 0
                print(f"  {model} {label}: first token {first:5.2f}s, total {total:5.2f}s, {tokens} tokens ({rate:.0f} tok/s overall)")
        except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
            print(f"  {model} failed: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
