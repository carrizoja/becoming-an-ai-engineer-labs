"""Structured output: extract a typed object from an email and validate it.

Run (Ollama, free):      uv run module-01-prompt-engineering/03-structured-output/structured.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/03-structured-output/structured.py
"""

import os
import sys
from typing import Literal

from dotenv import load_dotenv
from litellm import completion
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EXTRA = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}


# The schema is the output contract. Pydantic turns it into JSON Schema for the model
# and validates whatever comes back.
class SupportRequest(BaseModel):
    customer_name: str
    company: str | None = Field(description="Company name, or null if not mentioned")
    product: str
    urgency: Literal["low", "medium", "high"]
    issues: list[str] = Field(description="Each distinct problem, in a few words")
    wants_refund: bool


EMAIL = """Hi team,
This is Dana Ortiz from Brightline Logistics. Since Monday our Route Planner
dashboard takes over a minute to load, and yesterday two drivers lost their
saved routes. We have a fleet going out at 6 a.m. tomorrow, so we need this
fixed today. We are not asking for money back, just a working product.
Thanks, Dana"""


def main() -> int:
    try:
        response = completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Extract the support request from the email. Use only facts in the email.",
                },
                {"role": "user", "content": f"<email>\n{EMAIL}\n</email>"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "support_request", "schema": SupportRequest.model_json_schema()},
            },
            temperature=0,
            **EXTRA,
        )
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {MODEL} failed: {error}", file=sys.stderr)
        return 1

    raw = response.choices[0].message.content or ""
    print("Raw model output:")
    print(raw, "\n")

    # Never trust the shape: validate before your code touches the data.
    try:
        request = SupportRequest.model_validate_json(raw)
    except ValidationError as error:
        print(f"The output did not match the schema:\n{error}", file=sys.stderr)
        return 1

    print("Validated object:")
    print(f"  customer:     {request.customer_name} ({request.company or 'no company'})")
    print(f"  product:      {request.product}")
    print(f"  urgency:      {request.urgency}")
    print(f"  wants refund: {request.wants_refund}")
    for issue in request.issues:
        print(f"  issue:        {issue}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
