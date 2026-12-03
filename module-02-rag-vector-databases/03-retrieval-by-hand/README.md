# 03 · A retrieval pipeline by hand

The whole pipeline in one script, with no framework: embed the 79 chunks with `nomic-embed-text`, store them in Chroma through the `VectorStore` protocol, embed the question, take the top 4, and generate an answer that cites them by number. Lesson: *A retrieval pipeline by hand*.

```bash
uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py
uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py "What is few-shot prompting?"
CHROMA_PATH=.chroma uv run module-02-rag-vector-databases/03-retrieval-by-hand/pipeline_by_hand.py
```

No Docker: Chroma runs inside the script (in memory, or on disk with `CHROMA_PATH`; `.chroma/` is git-ignored). Change the number of chunks with `K=6`.

**Output shape:**

```
1. Indexed 79 chunks with ollama/nomic-embed-text (768 dimensions) in 2.0s
2. Question: ...
   [1] 0.626  Tool Calling Basics > Writing good tools  (tool-calling-basics--writing-good-tools--0)
   ...
3. Answer from ollama_chat/llama3.2: ... [2].
   Cited sources:
   [2] What an LLM Is > Temperature: how much randomness you allow
```

**What to notice:**

- The pipeline imports `ChromaStore` once. Everything else talks to the protocol in `rag/store.py`, which is why lesson 4 can swap the database without touching the pipeline.
- The best chunk is not always ranked first: for the default question the temperature chunk is second, behind a tool-calling chunk. The model still picks the right source because it reads all four.
- Similarity scores are close together (about 0.60 to 0.63). Cosine similarity ranks; it does not tell you whether a chunk is relevant.
