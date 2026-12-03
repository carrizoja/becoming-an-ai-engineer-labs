# 05 · Testing prompts

Run one sentiment prompt over a table of seven test cases (clear, mixed, sarcastic, injected, short, non-English), check two assertions per case, and print a pass rate. The script exits with code 1 when the pass rate falls below a threshold, so it can gate a CI job. Lesson: *Testing Prompts*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-01-prompt-engineering/05-testing-prompts/test_prompt.py` | `MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/05-testing-prompts/test_prompt.py` |
| TypeScript (AI SDK) | `node module-01-prompt-engineering/05-testing-prompts/test-prompt.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/05-testing-prompts/test-prompt.ts` |

Run the commands from the repository root. Change the gate with `PASS_THRESHOLD=0.9` (default `0.8`).

| Exit code | Meaning |
|-----------|---------|
| 0 | Pass rate at or above the threshold |
| 1 | Pass rate below the threshold: the prompt regressed |
| 2 | The model could not be reached |

**What to notice:**

- Each case checks the **format** (one of three allowed words) separately from the **label**. A format failure breaks your parser; a label failure is a wrong answer. You fix them differently.
- With `llama3.2`, the `mixed` case fails: the model calls "Great screen, but the battery barely lasts a morning" negative. The suite still passes at 86%, but now you have a known failure to work on.
- Runs use `temperature: 0`, which makes results repeatable on one machine but not guaranteed across models or versions. Rerun the suite whenever you change the prompt or the model.

**Try next:** add one sentence to the prompt that defines `mixed` ("use mixed when the review praises one thing and criticizes another"). Rerun. Did `mixed` pass, and did anything else break?
