"""Tool calling basics: let the model call a weather function, then answer.

Run (Ollama, free):      uv run module-01-prompt-engineering/04-tool-calling-basics/tools.py
Run (hosted, own key):   MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/04-tool-calling-basics/tools.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from litellm import completion

load_dotenv()

MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EXTRA = {"api_base": OLLAMA_URL} if MODEL.startswith("ollama") else {}
QUESTION = os.getenv("PROMPT", "Should I bring an umbrella in Lisbon today?")
MAX_STEPS = 3


# Your code, not the model, runs the tool. This stub stands in for a real weather API.
def get_weather(city: str) -> dict:
    forecasts = {
        "lisbon": {"condition": "rain", "temperature_c": 16, "chance_of_rain": 0.8},
        "madrid": {"condition": "sunny", "temperature_c": 24, "chance_of_rain": 0.05},
    }
    return {"city": city, **forecasts.get(city.lower(), {"condition": "unknown"})}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get today's weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Lisbon"}},
                "required": ["city"],
            },
        },
    }
]
REGISTRY = {"get_weather": get_weather}


def main() -> int:
    messages = [
        {"role": "system", "content": "You are a concise travel assistant. Use tools for facts you do not know."},
        {"role": "user", "content": QUESTION},
    ]
    try:
        # The loop: ask, run any requested tools, send results back, repeat until a text answer.
        for _ in range(MAX_STEPS):
            response = completion(model=MODEL, messages=messages, tools=TOOLS, temperature=0, **EXTRA)
            message = response.choices[0].message
            if not message.tool_calls:
                print(f"Answer: {message.content}")
                return 0

            messages.append(message.model_dump())
            for call in message.tool_calls:
                args = json.loads(call.function.arguments)
                result = REGISTRY[call.function.name](**args)
                print(f"Tool call: {call.function.name}({args}) -> {result}")
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.function.name, "content": json.dumps(result)}
                )
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {MODEL} failed: {error}", file=sys.stderr)
        return 1

    print(f"No final answer after {MAX_STEPS} steps.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
