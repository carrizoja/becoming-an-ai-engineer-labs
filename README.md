# Becoming an AI Engineer: Labs

Runnable exercises for [Becoming an AI Engineer](https://github.com/carrizoja/becoming-an-ai-engineer). Every lesson with a hands-on exercise links to its folder here. Each exercise runs in **Python (LiteLLM)** and **TypeScript (AI SDK)**, and works with a free local model or with your own API key.

## 1. Choose how you reach a model

### Free: Ollama on your computer (default)

You need about 8 GB of RAM for small models.

1. Install Ollama from [ollama.com](https://ollama.com) and start it:

   ```bash
   ollama serve
   ```

2. Download the default course model:

   ```bash
   ollama pull llama3.2
   ```

3. Only for the in-browser playground on the course site: allow the site to call Ollama, then restart it. Use the site's address, for example:

   ```bash
   OLLAMA_ORIGINS=https://<course-site> ollama serve
   ```

   The exercises in this repository do not need this step: they call Ollama from your terminal, not from a browser.

### Your own key: a hosted provider

1. Copy `.env.example` to `.env` and fill in the key for the provider you use. `.env` is ignored by git; never commit a key.
2. Pick the model with the `MODEL` variable when you run an exercise:

   | Provider | Python (LiteLLM) | TypeScript (AI SDK) |
   |----------|------------------|---------------------|
   | Ollama (default) | `ollama_chat/llama3.2` | `ollama:llama3.2` |
   | OpenAI | `openai/gpt-4.1-mini` | `openai:gpt-4.1-mini` |
   | Anthropic | `anthropic/claude-haiku-5-5` | `anthropic:claude-haiku-5-5` |
   | Google Gemini | `gemini/gemini-2.5-flash` | `google:gemini-2.5-flash` |

## 2. Install

```bash
# Python 3.11+ with uv (https://docs.astral.sh/uv/)
uv sync

# Node.js 22.18+ (runs .ts files directly)
npm install
```

## 3. Run your first exercise

```bash
uv run module-00-foundations/04-provider-agnostic-api/hello.py
node module-00-foundations/04-provider-agnostic-api/hello.ts
```

Both stream a one-sentence answer from Ollama. To use another model, prefix the command, for example `MODEL=ollama_chat/qwen2.5 uv run ...`.

## Layout

```
module-00-foundations/
  01-what-is-an-llm/     one folder per lesson: a .py, a .ts, and a README.md
  ...
  05-local-models-with-ollama/
module-01-prompt-engineering/
  ...
```
