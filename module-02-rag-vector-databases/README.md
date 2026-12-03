# Module 2 · RAG & Vector Databases

Python-only exercises. Every one searches the same corpus (the course's own Module 0 and Module 1 lessons, 79 chunks) with the same labelled questions, so differences between runs come from the technique or the store, not the data.

| Folder | What it shows | Needs |
|--------|---------------|-------|
| [01-why-rag](01-why-rag/) | Answers without and with retrieved context | Ollama |
| [02-chunking-strategies](02-chunking-strategies/) | Hit rate at three chunk sizes | Ollama |
| [03-retrieval-by-hand](03-retrieval-by-hand/) | The full pipeline: index, retrieve, cite (Chroma) | Ollama |
| [04-vector-databases-compared](04-vector-databases-compared/) | Chroma, pgvector, Weaviate, Pinecone on the same vectors | Ollama, Docker, optional Pinecone key |
| [05-grounded-answers](05-grounded-answers/) | Numbered citations and a structured-output variant | Ollama |
| [06-evaluating-rag](06-evaluating-rag/) | recall@k per store and an LLM-judge faithfulness check | Ollama, Docker |

Pull the embedding model once: `ollama pull nomic-embed-text` (the chat model stays `llama3.2`).

## Shared code: `rag/`

| File | Role |
|------|------|
| `corpus.json`, `questions.json` | The chunks and the labelled questions (the last question is unanswerable on purpose) |
| `data.py` | Loads them as `Chunk` and `Question` |
| `embeddings.py` | LiteLLM embeddings, default `ollama/nomic-embed-text`, override with `EMBED_MODEL` |
| `store.py` | The `VectorStore` protocol: `upsert(chunks, vectors)`, `query(vector, k)`, `close()` |
| `adapters/` | One file per database; each implements the protocol and nothing else |
| `pipeline.py` | Index, retrieve, and generate with numbered citations |
| `evaluation.py` | recall@k, hit@k, and the store comparison used by lessons 4 and 6 |

## Adapter tests

```bash
docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
uv run pytest module-02-rag-vector-databases/tests -rs
```

Each test stores three chunks with hand-made vectors and checks that the nearest one comes back first. A store that cannot be reached (Docker down, no `PINECONE_API_KEY`) is reported as skipped, with the reason.
