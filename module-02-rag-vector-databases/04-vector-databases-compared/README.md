# 04 · Vector databases compared

Embed the corpus and the questions once, then send the identical vectors to every store and print one row per store. Lesson: *Vector databases compared*.

| Store | Runs as | Setup |
|-------|---------|-------|
| Chroma | Embedded in the Python process | none |
| pgvector | Postgres 17 with the `vector` extension, in Docker | compose file |
| Weaviate | Server in Docker, bring-your-own vectors (no vectorizer module) | compose file |
| Pinecone | Hosted serverless index, free tier | `PINECONE_API_KEY` |

```bash
docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
uv run module-02-rag-vector-databases/04-vector-databases-compared/compare_stores.py
PINECONE_API_KEY=... uv run module-02-rag-vector-databases/04-vector-databases-compared/compare_stores.py
docker compose -f module-02-rag-vector-databases/docker-compose.yml down
```

The compose file maps pgvector to host port `5433` and Weaviate to `8090` (gRPC `50051`) so it does not clash with a local Postgres or web server. Change them with `PG_PORT`, `WEAVIATE_PORT`, and `WEAVIATE_GRPC_PORT`, and pass the same variables to the script. Without a Pinecone key, or with a Docker service down, that store is skipped with a one-line reason and the script still exits 0.

**Output shape:**

```
store       recall@5    hit@5  index s  query ms (median)
chroma          0.75   14/18      0.04                0.7
pgvector        0.75   14/18      0.05                0.7
weaviate        0.75   14/18      0.02                0.7
pinecone: skipped: set PINECONE_API_KEY to run it (free key at https://app.pinecone.io)
```

`recall@5` is the mean share of each answerable question's expected chunks found in the top 5; `hit@5` counts questions with at least one expected chunk in the top 5. Timings are from one local run and exclude embedding.

**What to notice:**

- Same vectors in, same neighbours out. On 79 chunks every store returns the same ranking, so recall is identical. Retrieval quality comes from the embedding model and the chunks, not the database.
- What differs is everything around it: Chroma needs nothing, pgvector puts vectors next to your relational data and queries them with SQL, Weaviate is a dedicated server with its own schema, and Pinecone is a network call to a managed service (expect tens of milliseconds per query instead of under one).
- Each adapter in `rag/adapters/` is one small file. Read two side by side: the protocol is the same, the client APIs are not.
