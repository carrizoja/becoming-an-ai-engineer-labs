"""Count tokens the way the provider bills them, then compute a context budget.

Run (Ollama, free):      uv run module-00-foundations/02-tokens-and-context-windows/tokens.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini CONTEXT_LIMIT=1047576 uv run module-00-foundations/02-tokens-and-context-windows/tokens.py
"""

import os
import sys

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# The window your request actually gets. Ollama defaults to a few thousand tokens
# unless you raise num_ctx, even when the model itself supports far more.
CONTEXT_LIMIT = int(os.getenv("CONTEXT_LIMIT", "4096"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "512"))

# Roughly the same length in characters, very different in tokens.
SAMPLES = {
    "English prose": "The quick brown fox jumps over the lazy dog near the river bank.",
    "Spanish prose": "El veloz zorro marrón salta sobre el perro perezoso junto al río.",
    "Code": "const x=await fetch(`${API}/v2/users?id=${uid}&sort=desc`);x.ok&&go();",
    "UUIDs": "3f2b9c1e-7d4a-4e8b-9a1f-2c6d8e0b5a7f 9e1d2c3b-4a5f-6e7d-8c9b-0a1f2e3d4c5b",
}
PARAGRAPH = "Every request shares one context window across instructions, history, documents, and the reply. "


def count_input_tokens(text: str) -> int:
    """Send the text and read back the provider's own count of input tokens."""
    extra = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}
    response = completion(
        model=MODEL,
        messages=[{"role": "user", "content": text}],
        max_tokens=1,  # We only want the count, not an answer.
        **extra,
    )
    return response.usage.prompt_tokens


def main() -> int:
    print(f"Model: {MODEL}\n")
    try:
        print("Same length, different token cost (includes chat-template overhead):")
        for label, text in SAMPLES.items():
            tokens = count_input_tokens(text)
            print(f"  {label:<14} {len(text):>3} chars -> {tokens:>3} tokens")

        print(f"\nGrowing prompt vs. a {CONTEXT_LIMIT}-token window, reserving {MAX_OUTPUT_TOKENS} for the reply:")
        for copies in (1, 50, 250):
            tokens = count_input_tokens(PARAGRAPH * copies)
            remaining = CONTEXT_LIMIT - tokens - MAX_OUTPUT_TOKENS
            status = "fits" if remaining >= 0 else "DOES NOT FIT"
            print(f"  {copies:>3} paragraphs -> {tokens:>5} tokens, {remaining:>6} left  ({status})")
            if tokens >= CONTEXT_LIMIT:
                print("      ^ the count hit the window: the server truncated the prompt without raising an error")
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {MODEL} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
