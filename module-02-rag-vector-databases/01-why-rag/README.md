# 01 · Why RAG

Ask three questions about this course twice: once with only the question (closed book), once with the four most similar lesson chunks retrieved from Chroma and numbered in the prompt. The third question is not covered by the lessons. Lesson: *Why RAG, and when not to use it*.

```bash
uv run module-02-rag-vector-databases/01-why-rag/why_rag.py
```

Run from the repository root. No Docker: Chroma runs inside the script. Hosted models: `MODEL=openai/gpt-4.1-mini EMBED_MODEL=openai/text-embedding-3-small uv run ...`.

**Output shape:** per question, the closed-book answer, the grounded answer with `[n]` citations, and the headings of the retrieved chunks.

**What to notice:**

- Closed book, `llama3.2` either admits it does not know the course or answers a different question (it read "temperature for extraction" as a chemistry question). Neither is wrong for a model that never saw the course.
- With context, the answer quotes the lesson (temperature `0`) and cites the chunk it came from.
- For the uncovered question, the model is told to reply only `NOT_IN_SOURCES`. Watch whether it does so cleanly or mixes a guess with the token: that is what lessons 5 and 6 measure.

**When not to use RAG:** if the knowledge fits in the prompt every time, or the model already knows it, retrieval only adds latency and a new way to fail.
