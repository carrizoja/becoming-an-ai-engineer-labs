# Becoming an AI Engineer: Labs

Runnable exercises for [Becoming an AI Engineer](https://github.com/carrizoja/becoming-an-ai-engineer). Every lesson with a hands-on exercise links to its folder here. Modules 0 and 1 run in **Python (LiteLLM)** and **TypeScript (AI SDK)**; from Module 2 on, exercises are **Python-only**, except Module 3's TypeScript bridge (LangChain.js). Every exercise works with a free local model or with your own API key.

## 1. Choose how you reach a model

### Free: Ollama on your computer (default)

You need about 8 GB of RAM for small models.

1. Install Ollama from [ollama.com](https://ollama.com) and start it:

   ```bash
   ollama serve
   ```

2. Download the default course model:

   ```bash
   ollama pull llama3.2
   ```

3. Only for the in-browser playground on the course site: allow the site to call Ollama, then restart it. Use the site's address, for example:

   ```bash
   OLLAMA_ORIGINS=https://<course-site> ollama serve
   ```

   The exercises in this repository do not need this step: they call Ollama from your terminal, not from a browser.

### Your own key: a hosted provider

1. Copy `.env.example` to `.env` and fill in the key for the provider you use. `.env` is ignored by git; never commit a key.
2. Pick the model with the `MODEL` variable when you run an exercise:

   | Provider | Python (LiteLLM) | TypeScript (AI SDK) |
   |----------|------------------|---------------------|
   | Ollama (default) | `ollama_chat/llama3.2` | `ollama:llama3.2` |
   | OpenAI | `openai/gpt-4.1-mini` | `openai:gpt-4.1-mini` |
   | Anthropic | `anthropic/claude-haiku-5-5` | `anthropic:claude-haiku-5-5` |
   | Google Gemini | `gemini/gemini-2.5-flash` | `google:gemini-2.5-flash` |

## 2. Install

```bash
# Python 3.11+ with uv (https://docs.astral.sh/uv/)
uv sync

# Node.js 22.18+ (runs .ts files directly)
npm install
```

## 3. Run your first exercise

```bash
uv run module-00-foundations/04-provider-agnostic-api/hello.py
node module-00-foundations/04-provider-agnostic-api/hello.ts
```

Both stream a one-sentence answer from Ollama. To use another model, prefix the command, for example `MODEL=ollama_chat/qwen2.5 uv run ...`.

## 4. Module 2 setup: embeddings, Docker, Pinecone

Module 2 exercises are Python-only. They need:

1. The embedding model, once:

   ```bash
   ollama pull nomic-embed-text
   ```

2. Docker, for the pgvector and Weaviate exercises ([Docker Desktop](https://docs.docker.com/get-docker/) or Docker Engine). Start and stop both services from the repository root:

   ```bash
   docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d
   docker compose -f module-02-rag-vector-databases/docker-compose.yml down
   ```

   pgvector listens on `localhost:5433` and Weaviate on `localhost:8090` (gRPC `50051`). Chroma needs no Docker.

3. Optional, for Pinecone: a free-tier API key. Sign up at [app.pinecone.io](https://app.pinecone.io), open **API Keys**, create a key, and add it to `.env`:

   ```bash
   PINECONE_API_KEY=your-key
   ```

   The exercises create a serverless index named `ai-engineer-course-rag` (aws, us-east-1) on first use. Without a key, Pinecone is skipped with a one-line message.

## 5. Module 3 setup: LangChain and LlamaIndex

Module 3 rebuilds Module 2's pipeline with LangChain and LlamaIndex on the same chunks, questions, and evaluation code. It needs nothing beyond Section 4:

1. `uv sync` and `npm install` (Section 2) already install the frameworks, pinned to exact versions because their APIs change fast:

   | Language | Packages |
   |----------|----------|
   | Python | `langchain==1.5.2`, `langchain-chroma==1.2.0`, `langchain-ollama==1.2.0`, `langchain-text-splitters==1.2.0`, `llama-index-core==0.14.26`, `llama-index-embeddings-ollama==0.11.0`, `llama-index-llms-ollama==0.12.0`, `llama-index-vector-stores-chroma==0.7.0` |
   | TypeScript | `@langchain/core@1.5.2`, `@langchain/ollama@1.3.1`, `@langchain/pgvector@0.1.0`, `pg@8.23.1` |

2. Ollama with `nomic-embed-text` and `llama3.2`. Exercises 01 to 04 use Chroma in-process, with no Docker.
3. Docker only for exercise 05, the TypeScript bridge, which stores the chunks in Module 2's pgvector:

   ```bash
   docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d --wait pgvector
   node module-03-rag-frameworks/05-typescript-bridge/typescript_bridge.ts
   ```

Module 3 does not copy Module 2's code: [module-03-rag-frameworks/bootstrap.py](module-03-rag-frameworks/bootstrap.py) imports the `rag` package from Module 2, so both modules score with identical code.

## 6. Module 4 setup: agents

Module 4 builds on Module 2: it needs `nomic-embed-text` (above) and imports Module 2's `rag` package through [`module-04-ai-agents/bootstrap.py`](module-04-ai-agents/bootstrap.py), so nothing is copied. No Docker is needed; every agent searches Chroma.

1. The chat model, once:

   ```bash
   ollama pull llama3.1:8b
   ```

   Module 4 uses `llama3.1:8b` at temperature 0 for every agent. The [spike](module-04-ai-agents/spike.py) measured why: `llama3.2` (3B) searched successfully on 0 of 18 answerable questions, while `llama3.1:8b` searched on 18 of 18 with valid arguments every time. `llama3.2` stays the faithfulness judge, as in Module 2, so scores stay comparable. Override the agent model with `MODEL=...`.

2. The pinned framework versions come with `uv sync`:

   | Package | Version |
   |---------|---------|
   | `langchain` | 1.5.2 |
   | `langchain-chroma` | 1.2.0 |
   | `langchain-ollama` | 1.2.0 |
   | `langgraph` | 1.2.25 |

3. Run an exercise from the repository root, for example:

   ```bash
   uv run module-04-ai-agents/01-agent-loop/agent_loop.py
   ```

   Agents make several model calls per question, so the longer exercises print their progress. On a laptop, `02` and `03` take several minutes, `04` about 7, and `05` about 1. Shorter probes: `MAX_QUESTIONS=3` for `03`, and `MAX_TASKS=3` or `VERSIONS=hand-written` for `04`.

The deterministic tests need no model: `uv run pytest module-04-ai-agents/tests`.

## Coverage matrix

Where each tool and technique runs. Links go to the exercise folder.

| Tool or technique | Exercise |
|-------------------|----------|
| LiteLLM (chat) | [module-00 · 04-provider-agnostic-api](module-00-foundations/04-provider-agnostic-api/), every Module 1 and 2 exercise |
| LiteLLM (embeddings) | [module-02 · rag/embeddings.py](module-02-rag-vector-databases/rag/embeddings.py) |
| Ollama | [module-00 · 05-local-models-with-ollama](module-00-foundations/05-local-models-with-ollama/), default for every exercise |
| Chroma | [module-02 · 03-retrieval-by-hand](module-02-rag-vector-databases/03-retrieval-by-hand/) |
| pgvector | [module-02 · 04-vector-databases-compared](module-02-rag-vector-databases/04-vector-databases-compared/) |
| Weaviate | [module-02 · 04-vector-databases-compared](module-02-rag-vector-databases/04-vector-databases-compared/) |
| Pinecone | [module-02 · 04-vector-databases-compared](module-02-rag-vector-databases/04-vector-databases-compared/) |
| Chunking | [module-02 · 02-chunking-strategies](module-02-rag-vector-databases/02-chunking-strategies/) |
| Citations and structured output | [module-02 · 05-grounded-answers](module-02-rag-vector-databases/05-grounded-answers/) |
| recall@k | [module-02 · 06-evaluating-rag](module-02-rag-vector-databases/06-evaluating-rag/) |
| LLM-as-judge | [module-02 · 06-evaluating-rag](module-02-rag-vector-databases/06-evaluating-rag/) |
| LangChain (Python RAG chain) | [module-03 · 02-rag-with-langchain](module-03-rag-frameworks/02-rag-with-langchain/) |
| LlamaIndex (`CitationQueryEngine`) | [module-03 · 03-rag-with-llamaindex](module-03-rag-frameworks/03-rag-with-llamaindex/) |
| Framework defaults (splitters, prompts) | [module-03 · 04-framework-defaults](module-03-rag-frameworks/04-framework-defaults/) |
| LangChain.js + pgvector | [module-03 · 05-typescript-bridge](module-03-rag-frameworks/05-typescript-bridge/) |
| Agent loop (state, tool registry, step cap) | [module-04 · 01-agent-loop](module-04-ai-agents/01-agent-loop/) |
| Retrieval as a tool | [module-04 · 02-retrieval-as-a-tool](module-04-ai-agents/02-retrieval-as-a-tool/) |
| LangGraph (`create_agent`, `StateGraph`) | [module-04 · 03-agents-with-langgraph](module-04-ai-agents/03-agents-with-langgraph/) |
| Trajectory evaluation | [module-04 · 04-evaluating-agents](module-04-ai-agents/04-evaluating-agents/) |
| Agent guardrails (model-call cap, human approval, injection) | [module-04 · 05-agent-guardrails](module-04-ai-agents/05-agent-guardrails/) |

## Layout

```
module-00-foundations/
  01-what-is-an-llm/     one folder per lesson: a .py, a .ts, and a README.md
  ...
  05-local-models-with-ollama/
module-01-prompt-engineering/
  ...
module-02-rag-vector-databases/
  rag/                   shared Python package: corpus, embeddings, VectorStore, adapters
  01-why-rag/            one folder per lesson: a .py and a README.md
  ...
  06-evaluating-rag/
  docker-compose.yml     pgvector and Weaviate
module-03-rag-frameworks/
  bootstrap.py           imports Module 2's rag package
  01-what-frameworks-replace/   one folder per lesson: a .py (05 is a .ts) and a README.md
  ...
  05-typescript-bridge/
module-04-ai-agents/
  bootstrap.py           imports Module 2's rag package
  agent_tasks.json       labelled tasks for trajectory evaluation
  01-agent-loop/         one folder per lesson: a .py
  ...
  05-agent-guardrails/
  tests/                 deterministic tests, no model needed
```
