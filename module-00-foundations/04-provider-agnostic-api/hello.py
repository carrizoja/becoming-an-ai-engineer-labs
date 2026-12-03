"""Hello, model: stream one answer from an LLM with LiteLLM.

Run (Ollama, free):      uv run module-00-foundations/04-provider-agnostic-api/hello.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini uv run module-00-foundations/04-provider-agnostic-api/hello.py
"""

import os
import sys

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

# LiteLLM model names are "<provider>/<model>". Ollama is the free default.
MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PROMPT = os.getenv("PROMPT", "In one sentence, what is a token in a language model?")


def main() -> int:
    extra = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}
    try:
        stream = completion(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            stream=True,
            **extra,
        )
        for chunk in stream:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"\nRequest to {MODEL} failed: {error}", file=sys.stderr)
        return 1
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
