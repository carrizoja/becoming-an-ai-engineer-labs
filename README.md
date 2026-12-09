# Becoming an AI Engineer: Labs

Runnable exercises for [Becoming an AI Engineer](https://github.com/carrizoja/becoming-an-ai-engineer). Every lesson with a hands-on exercise links to its folder here. Modules 0 and 1 run in **Python (LiteLLM)** and **TypeScript (AI SDK)**; from Module 2 on, exercises are **Python-only**, except Module 3's TypeScript bridge (LangChain.js) and Module 5's TypeScript MCP client (AI SDK). Every exercise works with a free local model or with your own API key.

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

## 7. Module 5 setup: MCP

Module 5 serves Module 2's retriever and lessons over the Model Context Protocol and connects Module 4's agents to it. It needs Module 4's setup (`nomic-embed-text` and `llama3.1:8b`) and nothing else: no Docker, no account. [`module-05-mcp/bootstrap.py`](module-05-mcp/bootstrap.py) imports Module 2's `rag` package and Module 4's agent code, so nothing is copied.

1. `uv sync` and `npm install` (Section 2) install the MCP packages, pinned to exact versions:

   | Language | Package | Version |
   |----------|---------|---------|
   | Python | `mcp` (official SDK, `FastMCP`) | 1.30.0 |
   | Python | `langchain-mcp-adapters` | 0.3.2 |
   | TypeScript | `@ai-sdk/mcp` | 2.0.110 |

   `langchain-mcp-adapters` does not support `mcp` 2.x yet, so the exercises stay on 1.30.0, the latest 1.x release. The MCP Inspector runs through `npx` at `@modelcontextprotocol/inspector@2.18.0`; nothing installs it.

2. Run the course server, [`module-05-mcp/course_server.py`](module-05-mcp/course_server.py). Over stdio, its default transport, a client starts it for you, so you rarely run it by hand. Over HTTP, start it in its own terminal:

   ```bash
   # Streamable HTTP on http://127.0.0.1:8765/mcp
   TRANSPORT=streamable-http uv run module-05-mcp/course_server.py

   # The same, requiring "Authorization: Bearer <token>" on every request
   TRANSPORT=streamable-http AUTH_TOKEN=<token> uv run module-05-mcp/course_server.py
   ```

   | Variable | Default | Effect |
   |----------|---------|--------|
   | `TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
   | `PORT` | `8765` | HTTP port; the server listens on `127.0.0.1` only |
   | `AUTH_TOKEN` | unset | Over HTTP, require this bearer token; over stdio it has no effect |
   | `LOG_LEVEL` | `INFO` | Server log level on stderr; `WARNING` keeps it quiet |

   To inspect the server in a browser:

   ```bash
   npx -y @modelcontextprotocol/inspector@2.18.0 -e LOG_LEVEL=WARNING uv run module-05-mcp/course_server.py
   ```

3. Run an exercise from the repository root, for example:

   ```bash
   uv run module-05-mcp/01-what-mcp-is/what_mcp_is.py
   ```

   Every exercise starts the servers it needs and stops them when it ends. Exercises `01`, `02`, `04`, and `05` take under a minute; `03` evaluates every question and task twice, which takes about 6 minutes on a GPU (`MAX_QUESTIONS=3` and `MAX_TASKS=3` shorten it). Exercise `04` also runs the TypeScript client, [`remote_mcp.ts`](module-05-mcp/04-remote-mcp/remote_mcp.ts), which you can run alone against a server you started:

   ```bash
   node module-05-mcp/04-remote-mcp/remote_mcp.ts
   ```

The deterministic tests need no model: `uv run pytest module-05-mcp/tests`. Run Module 4's and Module 5's tests in separate commands: both modules define a `bootstrap` module, so one combined run fails.

## 8. Module 6 setup: LLMOps

Module 6 takes Module 4's agent and Module 5's course server to production: tracing, latency and cost, caching, a regression gate in CI, and a container deployment. It needs Module 4's setup (`nomic-embed-text` and `llama3.1:8b`); exercise `05` also needs Docker. No account. [`module-06-llmops/bootstrap.py`](module-06-llmops/bootstrap.py) imports Module 2's `rag` package, Module 4's agent code, and Module 5's course server, so nothing is copied; [`module-06-llmops/tracing.py`](module-06-llmops/tracing.py) holds the tracing setup the exercises share.

1. `uv sync` (Section 2) installs the tracing and caching packages, pinned to exact versions:

   | Package | Version | Used for |
   |---------|---------|----------|
   | `arize-phoenix` | 20.6.0 | the local trace server and its UI |
   | `arize-phoenix-otel` | 0.17.3 | `register()`: OpenTelemetry setup that sends spans to Phoenix |
   | `openinference-instrumentation-langchain` | 0.1.91 | spans for the agent and its model calls |
   | `openinference-instrumentation-mcp` | 2.1.9 | trace context from the MCP client to the server |
   | `langchain-community` | 0.4.2 | LangChain's `SQLiteCache` |

   They install OpenTelemetry's API and SDK 1.45.3. `langchain-community` prints a warning that it is being sunset; exercise `03` uses it only for the model cache.

2. Phoenix: exercises `01` and `02` start it on `127.0.0.1:6006` (OpenTelemetry over gRPC on `4317`) with its data in a temporary folder, and stop it when they end. Free both ports first. To look at a trace in Phoenix's UI before it stops:

   ```bash
   KEEP_PHOENIX=1 uv run module-06-llmops/01-tracing/tracing_an_agent.py
   ```

   `PHOENIX_PORT` and `PHOENIX_GRPC_PORT` change the ports.

3. Run an exercise from the repository root, for example:

   ```bash
   uv run module-06-llmops/01-tracing/tracing_an_agent.py
   ```

   | Exercise | Time on a GPU | Settings |
   |----------|---------------|----------|
   | `01-tracing` | about 40 s, most of it starting Phoenix and the server | `QUESTION` |
   | `02-latency-and-cost` | about 2.5 minutes | `MAX_QUESTIONS`, `QUESTIONS_PER_DAY` (default 10,000); prices in [`prices.json`](module-06-llmops/02-latency-and-cost/prices.json), with their date and sources |
   | `03-caching` | about 3 minutes | `MAX_QUESTIONS`, `THRESHOLD` (default 0.95) |
   | `04-regression-gate` | about 2 minutes live; instant on recorded outputs | see step 4 |
   | `05-deploying-the-server` | about 45 s; the first run downloads Ollama's image and the model and needs about 6.5 GB of disk | `CLEAN=1` also removes the Ollama model volume |

   Timings assume the model fits in GPU memory. Another program holding GPU memory (LM Studio, a second Ollama model) makes Ollama run part of the model on the CPU; `curl localhost:11434/api/ps` shows `size_vram` below `size` when that happens.

4. The regression gate, [`regression_gate.py`](module-06-llmops/04-regression-gate/regression_gate.py), compares the agent's scores with [`baseline.json`](module-06-llmops/04-regression-gate/baseline.json) and exits 1 when a metric drops more than its tolerance:

   ```bash
   # Live: the agent and the judge on llama3.1:8b; run it before merging a change to prompts, tools, or models
   uv run module-06-llmops/04-regression-gate/regression_gate.py live
   # The same with a misleading tool description: the gate fails
   uv run module-06-llmops/04-regression-gate/regression_gate.py live --inject-regression
   # Recorded outputs, with no model: what CI runs
   uv run module-06-llmops/04-regression-gate/regression_gate.py check module-06-llmops/04-regression-gate/recorded-outputs.json
   # Accept a new baseline after an intended change; review and commit both files it writes
   uv run module-06-llmops/04-regression-gate/regression_gate.py live --update-baseline
   ```

5. Docker, for exercise `05`: [`deploy.py`](module-06-llmops/05-deploying-the-server/deploy.py) builds the image, runs [`compose.yaml`](module-06-llmops/05-deploying-the-server/compose.yaml) as project `module-06-server`, and removes its containers and network when it ends. It needs port `8765` free on `127.0.0.1`. To run the server by hand:

   ```bash
   docker build -f module-06-llmops/05-deploying-the-server/Dockerfile --build-arg SERVER_VERSION=1.0.0 -t course-server:1.0.0 .
   SERVER_TAG=1.0.0 AUTH_TOKEN=$(openssl rand -base64 32) \
     docker compose -f module-06-llmops/05-deploying-the-server/compose.yaml up -d
   curl http://127.0.0.1:8765/health
   SERVER_TAG=1.0.0 AUTH_TOKEN=unused docker compose -f module-06-llmops/05-deploying-the-server/compose.yaml down
   ```

   | Variable | Default in the image | Effect |
   |----------|----------------------|--------|
   | `AUTH_TOKEN` | none: required | bearer token for `/mcp`; over HTTP the server refuses to start without it |
   | `TRANSPORT` | `streamable-http` | `streamable-http` or `stdio` |
   | `HOST` / `PORT` | `0.0.0.0` / `8765` | bind address inside the container; Compose publishes the port on the host's `127.0.0.1` only |
   | `LOG_LEVEL` | `INFO` | logs are JSON, one object per line on stdout |
   | `SERVER_VERSION` | the `--build-arg` | reported by `/health` |
   | `SEARCH_RESULTS` | `4` | sources per search; `0` is the exercise's broken release |
   | `SHUTDOWN_SECONDS` | `10` | how long SIGTERM waits for requests in flight |

The deterministic tests need no model and no Docker: `uv run pytest module-06-llmops/tests`. As with Modules 4 and 5, run each module's tests in its own command.

## 9. Module 7 setup: fine-tuning

Module 7 fine-tunes a small model to answer the course questions the way Module 2's pipeline asks: cite the sources, stay within three sentences, and refuse when the sources do not hold the answer. It trains a LoRA adapter on `Qwen/Qwen2.5-1.5B-Instruct` with a training set that `llama3.1:8b` writes, evaluates it with Module 2's judge and Module 6's regression gate, and serves it through Ollama. [`module-07-fine-tuning/bootstrap.py`](module-07-fine-tuning/bootstrap.py) imports Module 2's `rag` package and Module 6's gate, so nothing is copied; [`models.py`](module-07-fine-tuning/models.py) and [`evaluation.py`](module-07-fine-tuning/evaluation.py) hold the model loading and the evaluation the exercises share.

1. Ollama models: `llama3.1:8b` writes the training set and judges answers, `qwen2.5:1.5b` is the base model in Ollama, and `nomic-embed-text` retrieves the sources:
   ```bash
   ollama pull llama3.1:8b && ollama pull qwen2.5:1.5b && ollama pull nomic-embed-text
   ```
   The judge is `llama3.1:8b`, not Module 2's `llama3.2`. In the spike, `llama3.2` read sentences of the sources as claims of the answer and marked good answers unfaithful: it judged 6 of 18 answers from `qwen2.5:0.5b` faithful, where `llama3.1:8b` judged 14 of 17 ([`spike-results.json`](module-07-fine-tuning/spike-results.json)).
2. An NVIDIA GPU for exercises `03` and `04`. The reference machine has a GTX 1080 Ti (11 GB, Pascal); training in float32 peaks at about 7 GB of GPU memory, so plan on an 8 GB card. Exercises `01`, `02`, and `05` run the models through Ollama, and `05` merges the adapter on the CPU.
3. The `fine-tuning` dependency group. It is not installed by `uv sync`, and CI never installs it:
   ```bash
   uv sync --group fine-tuning
   uv run --group fine-tuning python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability())"
   ```

   | Package | Version | Used for |
   |---------|---------|----------|
   | `torch` | 2.14.1, CUDA 12.6 build | training and inference; the CUDA 12.8+ builds have no kernels for Pascal (sm_6x) and fail with "no kernel image is available" |
   | `transformers` | 5.27.0 | the base model and its tokenizer |
   | `peft` | 0.22.0 | LoRA: rank 16, alpha 32, dropout 0.05, on all seven projections |
   | `trl` | 1.19.0 | `SFTTrainer`, with the loss on the answer only |
   | `datasets` | 5.2.0 | the training and validation sets |
   | `bitsandbytes` | 0.50.2 | NF4 (4-bit, QLoRA) in exercise `03`'s comparison |
   | `sentencepiece` | 0.2.3 | llama.cpp's converter |
   | llama.cpp | `b13075` | exercise `05`: its CPU release for `llama-quantize`, and its source for `convert_hf_to_gguf.py` and `convert_lora_to_gguf.py` |

4. llama.cpp, for exercise `05`. The exercise looks in `LLAMA_CPP_DIR` (default `~/.cache/ai-engineer-course/llama.cpp-b13075`) and prints these commands when it is missing:
   ```bash
   D=~/.cache/ai-engineer-course/llama.cpp-b13075
   mkdir -p $D/bin $D/src
   curl -L https://github.com/ggml-org/llama.cpp/releases/download/b13075/llama-b13075-bin-ubuntu-x64.tar.gz | tar xz -C $D/bin
   curl -L https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13075.tar.gz | tar xz -C $D/src
   ```
5. Disk space, about 25 GB at the peak:

   | What | Size |
   |------|------|
   | The `fine-tuning` group (`torch` with its CUDA libraries, and the rest) | about 6.5 GB |
   | `Qwen/Qwen2.5-1.5B-Instruct`, downloaded to the Hugging Face cache on first use | 2.9 GB |
   | The Ollama models of step 1 | about 6.2 GB |
   | llama.cpp `b13075` | about 0.3 GB |
   | Exercise `05`'s intermediate files (the merged model and the GGUF files), removed at the end; `WORK_DIR` chooses where | about 9 GB |
   | Exercise `05`'s Ollama models: `module7-qwen-cited-q4_k_m`, `-q8_0`, and `-adapter` | about 2.7 GB |

6. Run the exercises in order: each one reads what the one before wrote, and the results of every exercise are committed, so you can also start from any of them.

   | Exercise | Time on a GTX 1080 Ti | Settings |
   |----------|-----------------------|----------|
   | `01-when-to-fine-tune` | about 5 minutes | `MAX_QUESTIONS`, `MODELS` |
   | `02-training-set` | about 15 minutes | `MAX_CHUNKS`, `OUTPUT_DIR` |
   | `03-lora` | about 17 minutes for 5 epochs | `EPOCHS`, `EVAL_EVERY`, `PRECISION` (`fp32`, `fp16`, `nf4`), `DEVICE`, `STEPS`, `OUTPUT_DIR` |
   | `04-evaluating` | about 15 minutes live; instant on recorded outputs | `check <outputs.json>` |
   | `05-serving` | about 9 minutes | `LLAMA_CPP_DIR`, `WORK_DIR` |

   Without a GPU, `03-lora` runs with `DEVICE=cpu PRECISION=fp32` only (`fp16` and `nf4` need CUDA). The spike measured about 65 seconds per example on the CPU, so the 5 epochs would take about 13 hours, and `EPOCHS=1` about 3 hours; the committed adapter in [`03-lora/adapter`](module-07-fine-tuning/03-lora/adapter/) lets you skip training. Exercise `04` needs the GPU; its recorded outputs let you run its gate without one (step 7).
7. Exercise `04`'s regression gate reuses Module 6's [`regression_gate.py`](module-06-llmops/04-regression-gate/regression_gate.py) with the adapter's [`baseline.json`](module-07-fine-tuning/04-evaluating/baseline.json), plus a format metric. It exits 1 when a metric drops more than its tolerance:
   ```bash
   uv run module-07-fine-tuning/04-evaluating/evaluating.py check module-07-fine-tuning/04-evaluating/outputs-adapter.json
   # The base model, before fine-tuning: fails on cited answers
   uv run module-07-fine-tuning/04-evaluating/evaluating.py check module-07-fine-tuning/04-evaluating/outputs-base.json
   ```
8. Exercise `05` leaves three Ollama models. Try one, then remove them:
   ```bash
   ollama run module7-qwen-cited-q8_0
   ollama rm module7-qwen-cited-q4_k_m module7-qwen-cited-q8_0 module7-qwen-cited-adapter
   ```

The deterministic tests need no GPU, no model, and not the `fine-tuning` group: `uv run pytest module-07-fine-tuning/tests`. The test that loads the model on the GPU runs only with `RUN_GPU_TESTS=1` and the `fine-tuning` group. As with the other modules, run each module's tests in its own command.

## Continuous integration

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs on every pull request and on pushes to `main`: `uv sync --locked`, Modules 4, 5, 6, and 7's deterministic tests, Module 6's regression gate on recorded outputs, and Module 7's gate on the fine-tuned model's recorded outputs (exercise `04`'s adapter and exercise `05`'s `Q8_0` model). It runs no model and installs no GPU package; run the live gates (Section 8, step 4, and Section 9, step 7) before merging a change to prompts, tools, or models.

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
| MCP (protocol, stdio, JSON-RPC messages) | [module-05 · 01-what-mcp-is](module-05-mcp/01-what-mcp-is/) |
| MCP server (`FastMCP`: tools, resources, prompts) and MCP Inspector | [module-05 · 02-building-a-server](module-05-mcp/02-building-a-server/) |
| MCP client in an agent (`langchain-mcp-adapters`) | [module-05 · 03-agents-as-mcp-clients](module-05-mcp/03-agents-as-mcp-clients/) |
| Remote MCP (Streamable HTTP, AI SDK `@ai-sdk/mcp`) | [module-05 · 04-remote-mcp](module-05-mcp/04-remote-mcp/) |
| MCP security (tool poisoning, shadowing, allowlist, approval, bearer token) | [module-05 · 05-mcp-security](module-05-mcp/05-mcp-security/) |
| Tracing (OpenTelemetry, OpenInference, Phoenix), across an MCP server | [module-06 · 01-tracing](module-06-llmops/01-tracing/) |
| Latency and cost (p50/p95, time to first token, priced tokens) | [module-06 · 02-latency-and-cost](module-06-llmops/02-latency-and-cost/) |
| Caching (LangChain model cache, exact, embedding, semantic) | [module-06 · 03-caching](module-06-llmops/03-caching/) |
| Regression gate (baseline, tolerances) and GitHub Actions | [module-06 · 04-regression-gate](module-06-llmops/04-regression-gate/) |
| Docker and Compose deployment (health check, JSON logs, graceful shutdown, rollback) | [module-06 · 05-deploying-the-server](module-06-llmops/05-deploying-the-server/) |
| When to fine-tune (prompting, RAG, or training, measured on the same questions) | [module-07 · 01-when-to-fine-tune](module-07-fine-tuning/01-when-to-fine-tune/) |
| Synthetic training data (a teacher model, validation split, refusals) | [module-07 · 02-training-set](module-07-fine-tuning/02-training-set/) |
| LoRA and QLoRA (PEFT, TRL `SFTTrainer`, loss curves, overfitting, float32/float16/NF4) | [module-07 · 03-lora](module-07-fine-tuning/03-lora/) |
| Evaluating a fine-tuned model (judge, regression gate, general-ability check) | [module-07 · 04-evaluating](module-07-fine-tuning/04-evaluating/) |
| Serving a fine-tuned model (merge, GGUF, Q4_K_M and Q8_0 quantization, Ollama Modelfile, `ADAPTER`) | [module-07 · 05-serving](module-07-fine-tuning/05-serving/) |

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
module-05-mcp/
  bootstrap.py           imports Module 2's rag package and Module 4's agent code
  course_server.py       the course MCP server, shared by every exercise
  01-what-mcp-is/        one folder per lesson: a .py (04 also has a .ts)
  ...
  05-mcp-security/
  tests/                 deterministic tests, no model needed
module-06-llmops/
  bootstrap.py           imports Module 2's rag package, Module 4's agent code, and Module 5's course server
  tracing.py             Phoenix, OpenInference setup, and the span tree, shared by the exercises
  traced_server.py       Module 5's course server with tracing, started by exercises 01 and 02
  01-tracing/            one folder per lesson: a .py (05 also has a Dockerfile and compose.yaml)
  ...
  05-deploying-the-server/
  tests/                 deterministic tests, no model or Docker needed
module-07-fine-tuning/
  bootstrap.py           imports Module 2's rag package and Module 6's regression gate
  models.py              the base model, its settings, and loading it with or without the adapter
  evaluation.py          retrieval, the judge, and the format checks the exercises share
  01-when-to-fine-tune/  one folder per lesson: a .py and its committed results
  ...
  05-serving/
  tests/                 deterministic tests, no GPU, model, or fine-tuning group needed
.github/workflows/
  tests.yml              CI: deterministic tests and the regression gate on recorded outputs
```
