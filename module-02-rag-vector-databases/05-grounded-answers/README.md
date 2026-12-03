# 05 · Grounded answers with citations

Two ways to make the model show its sources, on two answerable questions and one it cannot answer. Lesson: *Grounded answers with citations*.

1. **Inline markers:** the sources are numbered `[1]..[4]` in the user message, followed by the instruction to answer in one to three sentences, end each sentence with its source number, and reply only `NOT_IN_SOURCES` when no source answers. The script parses the `[n]` markers and checks that each number exists.
2. **Structured output:** the same sources, with a Pydantic schema `GroundedAnswer(answer: str, citations: list[int])` sent as the response format. A validator rejects citation numbers outside `1..k`, using the number of sources passed in the validation context.

```bash
uv run module-02-rag-vector-databases/05-grounded-answers/grounded_answers.py
```

**Output shape:** per question, the numbered sources, the inline answer with a `check:` line (`cites [1], all exist`, `no citations`, `refused (NOT_IN_SOURCES)`), and the raw structured JSON with its validation result.

**What to notice:**

- The instructions come after the sources. In the course's spike with `llama3.2`, a refusal sentence in the system prompt made the model refuse answerable questions and mix answers with refusals; this layout gave a clean format every time.
- Both variants can cite a number that exists and still misstate the source. A valid citation proves the format, not the content. Lesson 6 checks the content.
- Small local models follow inline markers more reliably than a JSON schema, which is why the course playground uses markers. With a hosted model, structured output saves you the parsing.
