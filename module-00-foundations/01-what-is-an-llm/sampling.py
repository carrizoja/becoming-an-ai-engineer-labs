"""Same prompt, different answers: sample one prompt several times at two temperatures.

Run (Ollama, free):      uv run module-00-foundations/01-what-is-an-llm/sampling.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini uv run module-00-foundations/01-what-is-an-llm/sampling.py
"""

import os
import sys

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

# LiteLLM model names are "<provider>/<model>". Ollama is the free default.
MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PROMPT = os.getenv("PROMPT", "Invent a name for a coffee shop run by robots. Reply with the name only.")
SAMPLES = int(os.getenv("SAMPLES", "4"))
TEMPERATURES = (0.0, 1.0)


def sample(temperature: float) -> str:
    extra = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}
    response = completion(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=temperature,
        max_tokens=30,
        **extra,
    )
    return (response.choices[0].message.content or "").strip()


def main() -> int:
    print(f"Model:  {MODEL}\nPrompt: {PROMPT}\n")
    try:
        for temperature in TEMPERATURES:
            answers = [sample(temperature) for _ in range(SAMPLES)]
            print(f"temperature={temperature}  ({len(set(answers))} distinct of {SAMPLES})")
            for answer in answers:
                print(f"  - {answer}")
            print()
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {MODEL} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
