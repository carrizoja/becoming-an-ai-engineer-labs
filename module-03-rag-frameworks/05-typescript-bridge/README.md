# 05 · TypeScript bridge

Module 2's 79 chunks embedded with `nomic-embed-text` through LangChain.js, stored in pgvector with `PGVectorStore`, and scored on Module 2's labelled questions. Only retrieval is ported: the job is to show that the TypeScript pipeline returns the same chunks as the Python LangChain pipeline in exercise 02. Lesson: *TypeScript bridge*.

```bash
docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d --wait pgvector
node module-03-rag-frameworks/05-typescript-bridge/typescript_bridge.ts
docker compose -f module-02-rag-vector-databases/docker-compose.yml down   # when you are done
```

Run the commands from the repository root after `npm install`. Needs Node ≥ 22.18, which runs `.ts` files directly, Docker for pgvector (Module 2's Compose file, host port 5433; change it with `PG_PORT`), and Ollama with `nomic-embed-text`. The run takes a few seconds. Pinned versions: `@langchain/core@1.5.2`, `@langchain/ollama@1.3.1`, `@langchain/pgvector@0.1.0`, `pg@8.23.1`.

**Output shape:**

```
1. Indexed 79 Documents with nomic-embed-text in pgvector table module_03_langchainjs (cosine) in 1.3s
   Ids are UUIDs, e.g. what-is-an-llm--introduction--0 -> 5854b62e-7354-5cbf-83f9-1430555a203d; ...
2. Question: Which temperature should I use when extracting data from text?
   [1] distance 0.374  similarity 0.626  Tool Calling Basics > Writing good tools
   ...
3. Retrieval over 19 questions: recall@5 0.75, hit@5 14/18
4. LangChain.js + pgvector next to Python LangChain + Chroma (exercise 02)
   metric       Python  TypeScript
   recall@5       0.75        0.75
   hit@5         14/18       14/18
   Same scores and the same missed questions: the port retrieves what the Python pipeline retrieves.
```

**What to notice:**

- The numbers match Python exactly, down to the four missed questions and the 0.626 similarity of the top chunk, even though the language, the framework, and the database all changed. The input that decides retrieval, the same text through the same embedding model, did not change.
- `PGVectorStore` stores ids in a Postgres `uuid` column, so `what-is-an-llm--introduction--0` cannot be an id. The exercise derives a stable UUID from each chunk id and keeps the original in metadata, which is what the scoring reads.
- pgvector's score is a cosine **distance**, like Chroma's in Python LangChain: lower is closer, and similarity is `1 - distance`.
- If the runs ever differ, the exercise prints the first mismatching question and exits 1. Look first at the text reaching the embedder (metadata, whitespace), then at approximate search: an HNSW index can return a different fifth chunk than an exact scan.
- Python's totals and missed questions are pinned in the script, from exercise 02's run with the same pinned versions and models. A different embedding model changes both sides; rerun exercise 02 and update `PYTHON_LANGCHAIN`.
