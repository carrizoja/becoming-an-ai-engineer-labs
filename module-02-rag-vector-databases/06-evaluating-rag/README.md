# 06 · Evaluating RAG

Two measurements over all 19 questions. Lesson: *Evaluating RAG: recall@k and faithfulness*.

1. **Retrieval, per store:** recall@5 and hit@5 against the labelled chunk ids, for every store that is available (the same table as lesson 4).
2. **Faithfulness:** answer each question from Chroma's top 4 chunks, then ask an LLM judge to list the answer's claims and check each one against the chunks the answer cites. Answers that refuse, cite nothing, or cite a source that does not exist are classified without the judge.

```bash
docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
uv run module-02-rag-vector-databases/06-evaluating-rag/evaluate_rag.py
JUDGE_MODEL=openai/gpt-4.1-mini uv run module-02-rag-vector-databases/06-evaluating-rag/evaluate_rag.py
```

The default judge is `ollama_chat/llama3.2`, the same small model that writes the answers. Expect a few minutes on a laptop (two model calls per question; about 2.5 minutes on the machine these exercises were tested on). Each judge call is capped at 600 tokens and 120 seconds: a small model can loop inside a JSON schema, and the cap turns that into a `judge error` verdict instead of a run that never ends.

**Output shape:** the store table, then one line per question with its verdict (`faithful`, `unfaithful`, `correct refusal`, `refused`, `uncited`, `bad citation`, `judge error`), the answer, and the unsupported claims; then a summary and the faithfulness rate over the judged answers.

**What to notice:**

- Retrieval and generation fail separately. A question can have perfect recall and an unfaithful answer, or a faithful answer built on the wrong chunk.
- A judge as small as the answering model is noisy. In our test run, `llama3.2` as judge marked "nomic-embed-text produces 768 dimensions" as unsupported although the cited chunk says exactly that, and rated fewer than half the answers faithful. Read the cited chunks for a few verdicts yourself before you trust the rate, and use a stronger `JUDGE_MODEL` when you have a key.
- The judge checks claims only against the chunks the answer cites. A true sentence cited to the wrong chunk counts as unfaithful, which is what you want: the citation is the part a reader will check.
- Next steps beyond this module: reranking the top results, hybrid keyword plus vector search, and rewriting the question before retrieval.
