# 03 · RAG with LlamaIndex

Module 2's 79 chunks as LlamaIndex `TextNode`s in Chroma (cosine), answered by `CitationQueryEngine` twice: once with LlamaIndex's built-in citation prompt and once with Module 2's instructions. Both runs are scored with Module 2's own code: recall@5, hit@5, and faithfulness with the same LLM judge. Lesson: *RAG with LlamaIndex*.

```bash
uv run module-03-rag-frameworks/03-rag-with-llamaindex/rag_with_llamaindex.py
SKIP_ANSWERS=1 uv run module-03-rag-frameworks/03-rag-with-llamaindex/rag_with_llamaindex.py   # retrieval only, a few seconds
```

Needs Ollama with `nomic-embed-text` and `llama3.2`; no Docker. The full run generates and judges 38 answers, which takes about four minutes on a laptop. Pinned versions: `llama-index-core==0.14.26`, `llama-index-embeddings-ollama==0.11.0`, `llama-index-llms-ollama==0.12.0`, `llama-index-vector-stores-chroma==0.7.0`.

**Output shape:**

```
1. Indexed 79 TextNodes with nomic-embed-text in Chroma (cosine) in 2.2s
2. Question: Which temperature should I use when extracting data from text?
   [1] score 0.688  similarity 0.626  Tool Calling Basics > Writing good tools
   ...
3. Retrieval over 19 questions: recall@5 0.75, hit@5 14/18
4. CitationQueryEngine with the built-in prompt: ...
5. CitationQueryEngine with the Module 2 prompt: ...
6. LlamaIndex next to the Module 2 baseline
   metric                      Module 2  built-in  Module 2 prompt
   recall@5                        0.75      0.75             0.75
   hit@5                          14/18     14/18            14/18
   faithfulness                    7/17      3/11             5/18
   refused the unanswerable         1/1       0/1              1/1
```

**What to notice:**

- Retrieval matches Module 2 exactly, but only because each node excludes its metadata from the embedded text. Remove `excluded_embed_metadata_keys` and the vectors change (exercise 01 shows the text that would be embedded).
- LlamaIndex's score is **not** a cosine similarity. Its Chroma integration returns `exp(-distance)`: 0.688 for the chunk whose cosine similarity is 0.626 in Module 2 and in LangChain. Higher is still closer, so the ranking is the same, but a threshold copied from Module 2 would mean something else here.
- With the built-in prompt, `llama3.2` often cites in prose ("According to Source 3") instead of with `[n]` markers. Module 2's checker cannot verify those answers, so they count as uncited and only 11 of 19 answers could be judged. The built-in prompt also has no refusal token, so the unanswerable question gets a polite paragraph instead of `NOT_IN_SOURCES`.
- Module 2's instructions bring back checkable `[n]` citations and the refusal. The sources still use LlamaIndex's `Source 1:` layout, without Module 2's `(lesson > heading)` line, so this is Module 2's instructions in LlamaIndex's layout, not Module 2's prompt word for word.
- `Ollama(context_window=4096)` is set on purpose. With LlamaIndex's default (`-1`), Ollama loads `llama3.2` with its full 131,072-token window: a 24 GB load that spills onto the CPU, and Ollama may reload the model whenever the judge asks for its default window instead. In our run that took more than ten minutes before it was stopped, against about four with the setting.
- Faithfulness is one run with a small, noisy judge. Compare the two prompts loosely; retrieval is the stable comparison.
