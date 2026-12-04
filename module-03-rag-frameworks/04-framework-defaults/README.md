# 04 · Framework defaults

Module 2's sections, rebuilt from its 79 chunks, go through each framework's splitter with no arguments: LangChain's `RecursiveCharacterTextSplitter` and LlamaIndex's `SentenceSplitter`. The new chunks have new ids, so retrieval is scored at **section level**: a hit means one of the top 5 chunks comes from the same lesson and heading as an expected chunk. The Module 2 baseline is scored the same way, with Module 2's own embedding and store code, and all three appear in one table. The default prompts are shown, not scored. Lesson: *Framework defaults versus your choices*.

```bash
uv run module-03-rag-frameworks/04-framework-defaults/framework_defaults.py
SKIP_ANSWERS=1 uv run module-03-rag-frameworks/04-framework-defaults/framework_defaults.py   # no sample answer
```

Needs Ollama with `nomic-embed-text` and `llama3.2`; no Docker. The run takes about ten seconds. Pinned versions: `langchain-text-splitters==1.2.0`, `langchain-chroma==1.2.0`, `langchain-ollama==1.2.0`, `llama-index-core==0.14.26`, `llama-index-embeddings-ollama==0.11.0`, `llama-index-llms-ollama==0.12.0`, `llama-index-vector-stores-chroma==0.7.0`.

**Output shape:**

```
1. Rebuilt 68 sections from Module 2's 79 chunks (114-1108 characters each)
2. Default splitters
   LangChain RecursiveCharacterTextSplitter: 4000 characters, 200 overlap, separators ['\n\n', '\n', ' ', '']
   LlamaIndex SentenceSplitter: 1024 tokens, 200 overlap, splits on '\n\n\n', then sentences, then ' '
3. Section-level hit@5 over 18 answerable questions
   chunking                       chunks  avg chars   hit@5  index s
   Module 2 (800 chars, by hand)      79        497   15/18      1.4
   LangChain defaults                 68        561   15/18      1.5
   LlamaIndex defaults                68        561   15/18      1.7
4. Default prompts
   LangChain: none. ...
   LlamaIndex: as_query_engine() uses this ChatPromptTemplate for llama3.2: ...
5. LlamaIndex defaults answer, not judged
```

**What to notice:**

- Both defaults produce 68 chunks: one per section. The longest section is 1,108 characters, far below 4,000 characters or 1,024 tokens, so neither splitter ever splits. On this corpus, "default chunking" means "no chunking". On long documents the two would diverge, because one limit counts characters and the other counts tokens.
- All three rows score 15/18 at section level. That is coarser than Module 2's chunk-level 14/18: a chunk from the right section counts even when it is not the labelled chunk. Compare the rows with each other, never with 14/18.
- LangChain 1.x ships no RAG prompt. You write it yourself, as exercise 02 did with Module 2's.
- LlamaIndex's default query engine picks a **chat** template for a chat model. Its system rules say "Never directly reference the given context", the opposite of Module 2's numbered citations, and it has no refusal token. The answers are fluent but cannot be checked, which is why this exercise shows one instead of scoring them.
- The section id rides along as metadata and is excluded from the embedded text, as in exercises 02 and 03, so the vectors depend only on the chunk text.
