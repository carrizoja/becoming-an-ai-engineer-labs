# 01 · Hello, model

Stream one answer from a language model, first from local Ollama, then (optionally) from a hosted provider with your own key. Lesson: *Calling a model through a provider-agnostic API*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-00-foundations/01-hello-model/hello.py` | `MODEL=openai/gpt-4.1-mini uv run module-00-foundations/01-hello-model/hello.py` |
| TypeScript (AI SDK) | `node module-00-foundations/01-hello-model/hello.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-00-foundations/01-hello-model/hello.ts` |

Run the commands from the repository root. Change the question with `PROMPT="..."`.

**What to notice:** only the model name changes between providers. The rest of the code is the same: that is what "provider-agnostic" means.
