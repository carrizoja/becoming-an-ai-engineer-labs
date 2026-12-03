# 01 · What an LLM is

Send the same prompt several times at two temperatures and count how many different answers come back. Lesson: *What an LLM Is*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-00-foundations/01-what-is-an-llm/sampling.py` | `MODEL=openai/gpt-4.1-mini uv run module-00-foundations/01-what-is-an-llm/sampling.py` |
| TypeScript (AI SDK) | `node module-00-foundations/01-what-is-an-llm/sampling.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-00-foundations/01-what-is-an-llm/sampling.ts` |

Run the commands from the repository root. Change the prompt with `PROMPT="..."` and the number of samples with `SAMPLES=8`.

**What to notice:**

- At `temperature=0` the model almost always picks the most likely next token, so the answers usually repeat. Hosted providers do not promise identical output even then.
- At `temperature=1` the model samples from the full distribution, so the answers differ. Same input, different output: design your code for that.
