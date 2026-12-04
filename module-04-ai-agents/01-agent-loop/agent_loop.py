"""A hand-written agent loop: state, tools, a step cap, and a stop condition.

Run from the repository root:
    uv run module-04-ai-agents/01-agent-loop/agent_loop.py

Use another local or hosted model:
    MODEL=ollama_chat/llama3.1:8b uv run module-04-ai-agents/01-agent-loop/agent_loop.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

from litellm import completion

MODEL = os.getenv("MODEL", "ollama_chat/llama3.1:8b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PROMPT = os.getenv("PROMPT", "Should I bring an umbrella in Lisbon today?")
MAX_MODEL_CALLS = int(os.getenv("MAX_MODEL_CALLS", "4"))


@dataclass(frozen=True)
class Tool:
    """A model-visible schema paired with code the application owns."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class AgentState:
    """Everything the loop must carry from one model call to the next."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    model_calls: int = 0
    tool_calls: int = 0


def get_weather(city: str) -> dict[str, Any]:
    """A deterministic stub: the application, not the model, runs the tool."""
    forecasts = {
        "lisbon": {"condition": "rain", "temperature_c": 16, "chance_of_rain": 0.8},
        "madrid": {"condition": "sunny", "temperature_c": 24, "chance_of_rain": 0.05},
    }
    return {"city": city, **forecasts.get(city.lower(), {"condition": "unknown"})}


WEATHER = Tool(
    name="get_weather",
    description="Get today's weather forecast for a city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name, for example Lisbon."}},
        "required": ["city"],
        "additionalProperties": False,
    },
    handler=get_weather,
)
TOOLS = {WEATHER.name: WEATHER}


def model_extra(model: str) -> dict[str, str]:
    return {"api_base": OLLAMA_URL} if model.startswith("ollama") else {}


def run_agent(prompt: str = PROMPT) -> tuple[str, AgentState]:
    state = AgentState(
        messages=[
            {
                "role": "system",
                "content": "You are a concise travel assistant. Use tools for facts you do not know.",
            },
            {"role": "user", "content": prompt},
        ]
    )

    for step in range(1, MAX_MODEL_CALLS + 1):
        print(f"Step {step}: call {MODEL}", flush=True)
        response = completion(
            model=MODEL,
            messages=state.messages,
            tools=[tool.schema() for tool in TOOLS.values()],
            temperature=0,
            timeout=180,
            **model_extra(MODEL),
        )
        state.model_calls += 1
        message = response.choices[0].message
        calls = message.tool_calls or []

        # Stop condition: the model returned text without another tool request.
        if not calls:
            answer = (message.content or "").strip()
            print(f"Step {step}: stop — final answer: {answer}")
            return answer, state

        state.messages.append(message.model_dump())
        for call in calls:
            tool = TOOLS.get(call.function.name)
            if tool is None:
                raise ValueError(f"Model requested unknown tool {call.function.name!r}")
            arguments = json.loads(call.function.arguments)
            result = tool.handler(**arguments)
            state.tool_calls += 1
            print(f"Step {step}: tool {tool.name}({arguments}) -> {result}", flush=True)
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": tool.name,
                    "content": json.dumps(result),
                }
            )

    raise RuntimeError(f"Stopped after the {MAX_MODEL_CALLS}-model-call cap without a final answer")


def main() -> int:
    try:
        answer, state = run_agent()
    except Exception as error:  # Provider and malformed-tool errors are visible lesson output.
        print(f"Agent failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(
        f"Run complete: {state.model_calls} model calls, {state.tool_calls} tool calls, "
        f"{len(state.messages)} messages, answer={answer!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
