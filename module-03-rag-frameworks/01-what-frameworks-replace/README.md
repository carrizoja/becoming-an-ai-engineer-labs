# 01 · What a framework replaces, and what it hides

Module 2's by-hand pipeline mapped onto LangChain and LlamaIndex, step by step, and three decisions those frameworks make for you: the text that reaches the embedder, the instructions that reach the model, and the packages that reach your lock file. Lesson: *What a framework replaces, and what it hides*.

```bash
uv run module-03-rag-frameworks/01-what-frameworks-replace/what_frameworks_replace.py
```

No Ollama and no Docker: nothing here calls a model. Every class in the table is imported when the script runs, so if a framework moves or renames one, the script fails with the import error instead of printing a stale table.

**Output shape:**

```
1. The same pipeline, three ways (every name below was imported just now)
   Step                    By hand (Module 2)  LangChain                       LlamaIndex
   Split text into chunks  chunk_text          RecursiveCharacterTextSplitter  SentenceSplitter
   ...
2. The text that reaches the embedder, for chunk what-is-an-llm--introduction--0
   LlamaIndex: 536 characters by default; it prepends the metadata:
   ...
3. The instructions that reach the model, without the sources and the question
   ...
4. The packages that reach your lock file
   LangChain:  +21 more on top of that (...)
   LlamaIndex: +36 more on top of that (...)
```

**What to notice:**

- Every by-hand step has a framework class, so a framework does not do anything new here. It gives each step a name and a default.
- LlamaIndex embeds a node's metadata together with its text unless you exclude it. The same chunk becomes 536 characters instead of 482, so its vector changes and retrieval can change without any error. Lessons 2 and 3 exclude it to keep the comparison with Module 2 fair.
- LlamaIndex's citation engine comes with 686 characters of instructions and a worked example that you never wrote. LangChain's pinned packages ship no RAG prompt, so you write your own, as in Module 2.
- The package counts depend on your platform and on what is already installed. Both stacks add their dependencies on top of the by-hand pipeline's, and every new package has to be updated, checked for vulnerabilities, and kept compatible.
