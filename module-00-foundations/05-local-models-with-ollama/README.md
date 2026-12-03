# 05 · Local models with Ollama

List the models installed in your Ollama, then time the same prompt twice: once right after unloading the model (cold) and once with it in memory (warm). Lesson: *Local Models with Ollama*. This exercise needs Ollama; it has no hosted variant.

| Language | Run |
|----------|-----|
| Python (LiteLLM) | `uv run module-00-foundations/05-local-models-with-ollama/local_models.py` |
| TypeScript (AI SDK) | `node module-00-foundations/05-local-models-with-ollama/local_models.ts` |

Run the commands from the repository root. Compare several models with `MODELS=llama3.2,qwen2.5` (pull them first with `ollama pull <name>`).

**What to notice:**

- The size, parameter count, and quantization of each model. A 3B model at 4-bit quantization fits in about 2 GB.
- The cold run waits seconds before the first token while Ollama loads the model; the warm run starts almost at once.
- Tokens per second depend on your hardware. Measure on the machine your users will have.
