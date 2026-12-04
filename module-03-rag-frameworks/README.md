# Module 3 · RAG Frameworks

Module 2's pipeline rebuilt with LangChain and LlamaIndex, on the same 79 chunks, the same labelled questions, and the same evaluation code, so every number is directly comparable with Module 2's. Python exercises unless the table says otherwise.

| Folder | What it shows | Needs |
|--------|---------------|-------|
| [01-what-frameworks-replace](01-what-frameworks-replace/) | Module 2's steps mapped onto both frameworks, and what their defaults hide | Nothing beyond `uv sync` |
| [02-rag-with-langchain](02-rag-with-langchain/) | The same chunks in Chroma through LangChain, a retrieve-then-answer chain, and Module 2's scores | Ollama |
| [03-rag-with-llamaindex](03-rag-with-llamaindex/) | The same chunks through LlamaIndex's CitationQueryEngine, with its built-in prompt and with Module 2's | Ollama |
| [04-framework-defaults](04-framework-defaults/) | Each framework's default splitter on Module 2's sections, scored at section level next to the baseline, and the default prompts | Ollama |
| [05-typescript-bridge](05-typescript-bridge/) | **TypeScript.** The same chunks through LangChain.js into pgvector, with retrieval that matches the Python run | Ollama, Docker (pgvector) |

## Shared code

Module 3 does not copy Module 2's `rag` package. `bootstrap.py` puts `module-02-rag-vector-databases` on the import path, so `from rag.evaluation import score_retrieval` runs exactly the code Module 2 measured with. Import `bootstrap` before any `rag` import.

## Spike

`spike_python.py` and `spike_typescript.ts` measured the pinned framework versions against the Module 2 baseline before the lessons were written. Their output is in `spike-results.json`.
