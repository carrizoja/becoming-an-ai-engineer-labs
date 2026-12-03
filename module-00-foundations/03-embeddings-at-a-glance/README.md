# 03 · Embeddings at a glance

Turn a question and five sentences into vectors, then rank the sentences by cosine similarity to the question. Lesson: *Embeddings at a Glance*.

Pull the embedding model once: `ollama pull nomic-embed-text`.

| Language | Run with Ollama | Run with your own key |
|----------|-----------------|-----------------------|
| Python (LiteLLM) | `uv run module-00-foundations/03-embeddings-at-a-glance/similarity.py` | `EMBEDDING_MODEL=openai/text-embedding-3-small uv run module-00-foundations/03-embeddings-at-a-glance/similarity.py` |
| TypeScript (AI SDK) | `node module-00-foundations/03-embeddings-at-a-glance/similarity.ts` | `EMBEDDING_MODEL=openai:text-embedding-3-small node --env-file=.env module-00-foundations/03-embeddings-at-a-glance/similarity.ts` |

Run the commands from the repository root. Try your own question with `QUERY="..."`. Anthropic has no embedding model; use Ollama, OpenAI, or Google (`gemini/gemini-embedding-001` in Python, `google:gemini-embedding-001` in TypeScript).

**What to notice:**

- The two refund sentences rank first even though neither contains the word "money". The sentence that does contain "money" ranks lower.
- Scores are only meaningful relative to each other, and only between vectors from the same model. Never compare vectors from two different embedding models.
