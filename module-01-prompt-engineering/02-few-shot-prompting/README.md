# 02 · Few-shot prompting

Classify six support tickets twice with the same instruction: first with no examples (zero-shot), then with five input-output examples sent as earlier conversation turns (few-shot). The script scores both runs. Lesson: *Few-Shot Prompting*.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-01-prompt-engineering/02-few-shot-prompting/few_shot.py` | `MODEL=openai/gpt-4.1-mini uv run module-01-prompt-engineering/02-few-shot-prompting/few_shot.py` |
| TypeScript (AI SDK) | `node module-01-prompt-engineering/02-few-shot-prompting/few-shot.ts` | `MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/02-few-shot-prompting/few-shot.ts` |

Run the commands from the repository root.

**What to notice:**

- The instruction is a typical first draft: it names the categories but not the exact spelling or the reply format. Zero-shot, `llama3.2` answers in full sentences, so no answer can be parsed by code.
- With examples, every answer becomes a bare label such as `feature_request`. The examples taught the format without a single extra rule.
- Examples do not fix everything. With `llama3.2`, "Do you have a partner program for agencies?" can still come back as `feature_request`. The fix is a better example (a business question that is not a request), not more capital letters.
- Hosted models usually do better zero-shot. Compare the gap, not only the score.

**Try next:** add "Reply with the category only, in snake_case." to the instruction and rerun the zero-shot part. How much of the gap was format, and how much was judgment?
