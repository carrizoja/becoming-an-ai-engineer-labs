# 04 · Tool calling basics

Give the model one tool, `get_weather(city)`, and ask "Should I bring an umbrella in Lisbon today?". The model asks for the tool, your code runs it, the result goes back to the model, and the model writes the answer. Lesson: *Tool Calling Basics*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-01-prompt-engineering/04-tool-calling-basics/tools.py` | `MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/04-tool-calling-basics/tools.py` |
| TypeScript (AI SDK) | `node module-01-prompt-engineering/04-tool-calling-basics/tools.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/04-tool-calling-basics/tools.ts` |

Run the commands from the repository root. Change the question with `PROMPT="..."`.

**What to notice:**

- The model never runs code. It returns a tool call (a name plus JSON arguments); your program decides whether and how to run it.
- Python writes the loop by hand: ask, run the requested tools, append a `tool` message, ask again. TypeScript gets the same loop from `stopWhen: isStepCount(3)`. Both stop after 3 steps so a confused model cannot loop forever.
- The answer quotes numbers that exist only in the tool result (16°C, 80%). That is the point of tools: facts come from your system, not from the model's memory.
- Try `PROMPT="What is the capital of Portugal?"`. A good model answers without calling the tool. Small models sometimes call tools when they do not need to.

**Try next:** ask about Tokyo, a city the stub does not know. Does the model admit it, or does it make up a forecast?
