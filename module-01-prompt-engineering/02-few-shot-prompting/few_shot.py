"""Few-shot prompting: classify support tickets zero-shot, then with examples.

Run (Ollama, free):      uv run module-01-prompt-engineering/02-few-shot-prompting/few_shot.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/02-few-shot-prompting/few_shot.py
"""

import os
import sys

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EXTRA = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}

LABELS = ["billing", "bug", "feature_request", "other"]

# The prose names the categories, but leaves the exact spelling and the edge cases open.
INSTRUCTIONS = "Classify the support ticket as billing, bug, feature request, or other."

# Examples cover each label, one ambiguous case, and the exact output format: a bare label.
EXAMPLES = [
    ("I was charged twice for my March invoice.", "billing"),
    ("The export button does nothing when I click it.", "bug"),
    ("Could you add a dark mode to the dashboard?", "feature_request"),
    ("The app crashes when I try to update my credit card.", "bug"),
    ("Do you offer discounts for nonprofits?", "other"),
]

TICKETS = [
    ("My subscription renewed even though I cancelled it last week.", "billing"),
    ("Search results never load on the mobile app.", "bug"),
    ("Please let us schedule reports to be sent every Monday.", "feature_request"),
    ("Do you have a partner program for agencies?", "other"),
    ("After the last update, the invoice PDF shows the wrong total.", "bug"),
    ("It would be great to export charts as SVG.", "feature_request"),
]


def zero_shot(ticket: str) -> list[dict]:
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": ticket},
    ]


def few_shot(ticket: str) -> list[dict]:
    messages = [{"role": "system", "content": INSTRUCTIONS}]
    for example, label in EXAMPLES:
        messages.append({"role": "user", "content": example})
        messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": ticket})
    return messages


def classify(messages: list[dict]) -> str:
    response = completion(model=MODEL, messages=messages, temperature=0, **EXTRA)
    return (response.choices[0].message.content or "").strip()


def run(name: str, build) -> None:
    correct = well_formed = 0
    print(f"--- {name} ---")
    for ticket, expected in TICKETS:
        answer = classify(build(ticket))
        correct += answer == expected
        well_formed += answer in LABELS
        mark = "ok " if answer == expected else "BAD"
        print(f"{mark} expected={expected:<16} got={answer[:40]!r}")
    total = len(TICKETS)
    print(f"exact label: {correct}/{total}   valid format: {well_formed}/{total}\n")


def main() -> int:
    try:
        run("Zero-shot", zero_shot)
        run("Few-shot", few_shot)
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {MODEL} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
