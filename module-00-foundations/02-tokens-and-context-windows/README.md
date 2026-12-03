# 02 · Tokens and context windows

Ask the provider how many input tokens it counted for different texts, then check a growing prompt against a context budget. Lesson: *Tokens and Context Windows*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-00-foundations/02-tokens-and-context-windows/tokens.py` | `MODEL=openai/gpt-4.1-mini CONTEXT_LIMIT=1047576 uv run module-00-foundations/02-tokens-and-context-windows/tokens.py` |
| TypeScript (AI SDK) | `node module-00-foundations/02-tokens-and-context-windows/tokens.ts` | `MODEL=openai:gpt-4.1-mini CONTEXT_LIMIT=1047576 node --env-file=.env module-00-foundations/02-tokens-and-context-windows/tokens.ts` |

Run the commands from the repository root. `CONTEXT_LIMIT` is the window your request gets (default `4096`, a common Ollama default); `MAX_OUTPUT_TOKENS` is what you reserve for the reply (default `512`). Each request asks for a single output token, so a hosted run costs very little.

**What to notice:**

- Texts of the same length cost different numbers of tokens. Code, other languages, and random IDs cost more than plain English.
- Even a one-word message costs extra tokens: the chat template wraps every message.
- With Ollama, the largest prompt stops at exactly the window size. The server cut the prompt and still answered, with no error. A hosted provider rejects an oversized request instead.
