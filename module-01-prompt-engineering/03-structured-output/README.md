# 03 · Structured output

Extract a typed support request (name, company, product, urgency, issues, refund flag) from a free-text email. The schema is sent to the model, and the answer is validated before the code uses it. Lesson: *Structured Output*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM + Pydantic) | `uv run module-01-prompt-engineering/03-structured-output/structured.py` | `MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/03-structured-output/structured.py` |
| TypeScript (AI SDK + Zod) | `node module-01-prompt-engineering/03-structured-output/structured.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/03-structured-output/structured.ts` |

Run the commands from the repository root.

**What to notice:**

- One schema does two jobs. It tells the model what shape to produce, and it validates what comes back. Python uses a Pydantic model; TypeScript uses a Zod schema, so `output.urgency` is typed as `'low' | 'medium' | 'high'`.
- The email never says "high urgency". The model inferred it from "we need this fixed today". Schemas constrain the shape, not the judgment: check the values, too.
- Validation failures exit with code 1 and print the raw text. That is the behavior you want in production: fail loudly, never pass a half-parsed object downstream.
- For Ollama, `model.ts` sets `supportsStructuredOutputs: true`. Without it, the AI SDK only asks for "some JSON", and `llama3.2` invents its own keys. Try removing it and watch validation fail.

**Try next:** add a field `sentiment: "positive" | "neutral" | "negative"` to both schemas and rerun.
