"""Framework defaults: the raw section text through each framework's default splitter, scored at section level.

Run (Ollama, free):  uv run module-03-rag-frameworks/04-framework-defaults/framework_defaults.py
Retrieval only:      SKIP_ANSWERS=1 uv run module-03-rag-frameworks/04-framework-defaults/framework_defaults.py

Needs `ollama pull nomic-embed-text` and `ollama pull llama3.2`. No Docker: Chroma runs in this process.

Exercises 02 and 03 kept Module 2's 79 chunks, so only the framework changed. Here the chunking changes
too: Module 2's sections are rebuilt from those chunks and handed to each framework's splitter with no
arguments. The new chunks have new ids, so the labelled chunk ids no longer apply, and a retrieved chunk
counts as a hit when it comes from the same section (lesson + heading) as an expected chunk. The baseline
is scored the same way, with Module 2's own embedding and store code, so all three rows are comparable.

The prompt half is shown, not scored: LangChain ships no default RAG prompt, and LlamaIndex's default asks
for no citations, so Module 2's citation checker would have nothing to check.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Module 3's bootstrap
import bootstrap  # noqa: E402  puts Module 2's `rag` package on the import path

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_core.documents import Document as LangChainDocument  # noqa: E402
from langchain_ollama import OllamaEmbeddings  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from llama_index.core import Document as LlamaDocument  # noqa: E402
from llama_index.core import StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import SentenceSplitter  # noqa: E402
from llama_index.embeddings.ollama import OllamaEmbedding  # noqa: E402
from llama_index.llms.ollama import Ollama  # noqa: E402
from llama_index.vector_stores.chroma import ChromaVectorStore  # noqa: E402

from rag.adapters.chroma_store import ChromaStore  # noqa: E402
from rag.data import Chunk, Question, load_corpus, load_questions  # noqa: E402
from rag.embeddings import embed  # noqa: E402
from rag.pipeline import OLLAMA_URL  # noqa: E402

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
K = 5
DEFAULT_QUESTION = "Which temperature should I use when extracting data from text?"


def section_hits(questions: list[Question], retrieved_sections: list[list[str]]) -> int:
    """Module 2's section-level rule (exercise 02-chunking-strategies): any of the top k from an expected section."""
    hits = 0
    for question, sections in zip(questions, retrieved_sections):
        expected = {chunk_id.rsplit("--", 1)[0] for chunk_id in question.expected_chunk_ids}
        hits += bool(expected.intersection(sections[:K]))
    return hits


def average_chars(texts: list[str]) -> float:
    return sum(len(text) for text in texts) / len(texts)


def main() -> int:
    chunks = load_corpus()
    questions = [question for question in load_questions() if question.answerable]
    sections = bootstrap.load_module2_chunking().rebuild_sections(chunks)  # Module 2's code, not a copy
    lengths = [len(text) for _, text in sections]
    print(f"1. Rebuilt {len(sections)} sections from Module 2's {len(chunks)} chunks "
          f"({min(lengths)}-{max(lengths)} characters each)")

    # 2. The splitters, constructed with no arguments: these are the defaults a tutorial gets.
    langchain_splitter = RecursiveCharacterTextSplitter()
    llama_splitter = SentenceSplitter()
    print("\n2. Default splitters")
    print(f"   LangChain RecursiveCharacterTextSplitter: {langchain_splitter._chunk_size} characters, "
          f"{langchain_splitter._chunk_overlap} overlap, separators {langchain_splitter._separators}")
    print(f"   LlamaIndex SentenceSplitter: {llama_splitter.chunk_size} tokens, {llama_splitter.chunk_overlap} "
          f"overlap, splits on {llama_splitter.paragraph_separator!r}, then sentences, then {llama_splitter.separator!r}")

    rows: list[tuple[str, int, float, int, float]] = []
    # Chroma allows one set of client settings per process; Module 2's adapter turns telemetry off, so match it.
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    try:
        # Baseline: Module 2's 79 chunks with Module 2's own embedding and store code.
        started = time.perf_counter()
        store = ChromaStore(collection="module_03_defaults_baseline")
        store.upsert(chunks, embed([chunk.text for chunk in chunks]))
        retrieved = [[chunk.section for chunk, _ in store.query(vector, K)]
                     for vector in embed([question.question for question in questions])]
        rows.append(("Module 2 (800 chars, by hand)", len(chunks), average_chars([c.text for c in chunks]),
                     section_hits(questions, retrieved), time.perf_counter() - started))

        # LangChain: the section id rides along as metadata; only page_content is embedded.
        started = time.perf_counter()
        documents = langchain_splitter.split_documents(
            [LangChainDocument(page_content=text, metadata={"section": first.section}) for first, text in sections]
        )
        langchain_store = Chroma(
            collection_name="module_03_defaults_langchain",
            client=client,
            embedding_function=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        langchain_store.add_documents(documents)
        retrieved = [[d.metadata["section"] for d in langchain_store.similarity_search(q.question, k=K)]
                     for q in questions]
        rows.append(("LangChain defaults", len(documents), average_chars([d.page_content for d in documents]),
                     section_hits(questions, retrieved), time.perf_counter() - started))

        # LlamaIndex: exclude the section id from the embedded text, on the documents and on every node.
        started = time.perf_counter()
        nodes = llama_splitter.get_nodes_from_documents(
            [LlamaDocument(text=text, metadata={"section": first.section}) for first, text in sections]
        )
        for node in nodes:
            node.excluded_embed_metadata_keys = ["section"]
            node.excluded_llm_metadata_keys = ["section"]
        collection = client.get_or_create_collection(
            "module_03_defaults_llamaindex", configuration={"hnsw": {"space": "cosine"}}
        )
        index = VectorStoreIndex(
            nodes,
            storage_context=StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=collection)),
            embed_model=OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_URL),
        )
        retriever = index.as_retriever(similarity_top_k=K)
        retrieved = [[r.node.metadata["section"] for r in retriever.retrieve(q.question)] for q in questions]
        rows.append(("LlamaIndex defaults", len(nodes), average_chars([n.get_content() for n in nodes]),
                     section_hits(questions, retrieved), time.perf_counter() - started))
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed ({EMBED_MODEL}): {error}", file=sys.stderr)
        return 1

    print(f"\n3. Section-level hit@{K} over {len(questions)} answerable questions\n")
    print(f"   {'chunking':<30} {'chunks':>6} {'avg chars':>10} {'hit@' + str(K):>7} {'index s':>8}")
    for name, count, average, hits, seconds in rows:
        print(f"   {name:<30} {count:>6} {average:>10.0f} {f'{hits}/{len(questions)}':>7} {seconds:>8.1f}")
    print("\n   Section level is coarser than Module 2's chunk-level hit@5 (14/18): a chunk from the right section")
    print("   counts even when it is not the labelled chunk. Compare the rows with each other, not with 14/18.")

    # 4. Default prompts: shown, not scored.
    llm = Ollama(model=CHAT_MODEL, temperature=0, base_url=OLLAMA_URL, request_timeout=120, context_window=4096)
    engine = index.as_query_engine(llm=llm, similarity_top_k=K)
    template = engine.get_prompts()["response_synthesizer:text_qa_template"]
    selected = template.select(llm) if hasattr(template, "select") else template
    print("\n4. Default prompts")
    print("   LangChain: none. langchain 1.x ships no RAG prompt; you write the ChatPromptTemplate (exercise 02).")
    print(f"   LlamaIndex: as_query_engine() uses this {type(selected).__name__} for {CHAT_MODEL}:\n")
    for message in selected.format_messages(context_str="{context_str}", query_str="{query_str}"):
        for line in str(message.content).splitlines():
            print(f"   {message.role.value:>9} | {line}")
    print("\n   No numbered sources, no [n] citations, no NOT_IN_SOURCES token, and the system rules forbid")
    print("   referring to the context at all. Module 2's checker cannot verify these answers, so this exercise")
    print("   shows one instead of scoring them.")

    if os.getenv("SKIP_ANSWERS"):
        print("\n5. Sample answer skipped (SKIP_ANSWERS is set)")
        return 0
    try:
        response = engine.query(DEFAULT_QUESTION)
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed ({CHAT_MODEL}): {error}", file=sys.stderr)
        return 1
    print(f"\n5. LlamaIndex defaults answer, not judged\n   Question: {DEFAULT_QUESTION}")
    print(f"   Answer:   {' '.join(str(response).split())}")
    print("   Sources:  " + "; ".join(sorted({s.node.metadata['section'] for s in response.source_nodes})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
