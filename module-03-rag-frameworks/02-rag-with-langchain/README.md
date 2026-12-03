# 02 · RAG with LangChain

Module 2's 79 chunks as LangChain `Document`s in Chroma (cosine), a retrieve-then-answer chain that uses Module 2's prompt word for word, and Module 2's own scoring: recall@5, hit@5, and faithfulness with the same LLM judge. Lesson: *RAG with LangChain*.

```bash
uv run module-03-rag-frameworks/02-rag-with-langchain/rag_with_langchain.py
SKIP_ANSWERS=1 uv run module-03-rag-frameworks/02-rag-with-langchain/rag_with_langchain.py   # retrieval only, a few seconds
```

Needs Ollama with `nomic-embed-text` and `llama3.2`; no Docker. The full run generates and judges 19 answers, which takes about two minutes on a laptop. Pinned versions: `langchain==1.5.2`, `langchain-chroma==1.2.0`, `langchain-ollama==1.2.0`.

**Output shape:**

```
1. Indexed 79 Documents with nomic-embed-text in Chroma (cosine) in 1.7s
2. Question: Which temperature should I use when extracting data from text?
   [1] distance 0.374  similarity 0.626  Tool Calling Basics > Writing good tools
   ...
3. Retrieval over 19 questions: recall@5 0.75, hit@5 14/18
4. Answers by llama3.2 (top 4 chunks), judged by ollama_chat/llama3.2
    1. unfaithful      Why does asking the same thing twice give me different answers?
   ...
5. LangChain next to the Module 2 baseline
   metric          Module 2  LangChain
   recall@5            0.75       0.75
   hit@5              14/18      14/18
   faithfulness        7/17       7/17
```

**What to notice:**

- Retrieval matches Module 2 exactly: the same text reaches the same embedding model, so the same chunks come back. The framework changed the plumbing, not the results.
- Chroma's raw score through LangChain is a **distance**, where lower is closer. Module 2 printed a cosine **similarity**, where higher is closer. With cosine, similarity = 1 - distance: 0.374 becomes 0.626, the score Module 2 printed for the same chunk. Always check what a framework's score means before you set a threshold on it.
- The chain returns the retrieved `Document`s with the answer. Without them you cannot check the citations, and the judge has nothing to compare the answer with.
- The script checks that its `ChatPromptTemplate` produces exactly Module 2's prompt text, and stops if it does not. Faithfulness is one run with a small, noisy judge, so compare it loosely; retrieval is the stable comparison.
