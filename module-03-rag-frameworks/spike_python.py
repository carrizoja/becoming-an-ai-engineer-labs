"""Measure current LangChain and LlamaIndex behavior against Module 2's baseline.

Run from the repository root:
    uv run module-03-rag-frameworks/spike_python.py
"""

from __future__ import annotations

import json
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangChainDocument
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core import Document as LlamaDocument
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import CitationQueryEngine
from llama_index.core.query_engine.citation_query_engine import (
    CITATION_QA_TEMPLATE,
    CITATION_REFINE_TEMPLATE,
    DEFAULT_CITATION_CHUNK_OVERLAP,
    DEFAULT_CITATION_CHUNK_SIZE,
)
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from bootstrap import load_module2_chunking
from rag.data import Chunk, Question, load_corpus, load_questions
from rag.evaluation import RetrievalScore, score_retrieval

K = 5
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
METADATA_KEYS = ["chunk_id", "section", "lesson", "lesson_title", "heading"]


def score_dict(score: RetrievalScore) -> dict[str, float | int]:
    return {"recall_at_5": round(score.recall, 6), "hits": score.hits, "total": score.total}


def section_hits(rows: list[tuple[Question, list[str]]]) -> dict[str, int]:
    answerable = [(question, sections) for question, sections in rows if question.answerable]
    hits = 0
    for question, retrieved_sections in answerable:
        expected = {chunk_id.rsplit("--", 1)[0] for chunk_id in question.expected_chunk_ids}
        hits += bool(expected.intersection(retrieved_sections[:K]))
    return {"hits": hits, "total": len(answerable)}


def chunk_metadata(chunk: Chunk) -> dict[str, str]:
    return {
        "chunk_id": chunk.id,
        "section": chunk.section,
        "lesson": chunk.lesson,
        "lesson_title": chunk.lesson_title,
        "heading": chunk.heading,
    }


def langchain_store(name: str, documents: list[LangChainDocument], ids: list[str] | None = None) -> Chroma:
    store = Chroma(
        collection_name=name,
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(documents, ids=ids)
    return store


def run_langchain(chunks: list[Chunk], questions: list[Question]) -> tuple[dict[str, Any], Chroma]:
    documents = [LangChainDocument(page_content=chunk.text, metadata=chunk_metadata(chunk)) for chunk in chunks]
    store = langchain_store("module_03_spike_langchain", documents, [chunk.id for chunk in chunks])
    rows: list[tuple[Question, list[str]]] = []
    first_score = None
    for question in questions:
        results = store.similarity_search_with_score(question.question, k=K)
        if first_score is None and results:
            first_score = results[0][1]
        rows.append((question, [str(document.metadata["chunk_id"]) for document, _ in results]))
    return {
        "retrieval": score_dict(score_retrieval(rows, K)),
        "section_level": section_hits([(q, [value.rsplit("--", 1)[0] for value in ids]) for q, ids in rows]),
        "raw_score_example": first_score,
        "raw_score_meaning": "cosine distance; lower is closer",
    }, store


def llama_nodes(chunks: list[Chunk]) -> list[TextNode]:
    nodes = []
    for chunk in chunks:
        metadata = chunk_metadata(chunk)
        nodes.append(
            TextNode(
                text=chunk.text,
                id_=chunk.id,
                metadata=metadata,
                excluded_embed_metadata_keys=METADATA_KEYS,
                excluded_llm_metadata_keys=METADATA_KEYS,
            )
        )
    return nodes


def llama_index(nodes: list[TextNode], name: str) -> VectorStoreIndex:
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(name=name, configuration={"hnsw": {"space": "cosine"}})
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_URL),
    )


def run_llamaindex(chunks: list[Chunk], questions: list[Question]) -> tuple[dict[str, Any], VectorStoreIndex]:
    index = llama_index(llama_nodes(chunks), "module_03_spike_llamaindex")
    retriever = index.as_retriever(similarity_top_k=K)
    rows: list[tuple[Question, list[str]]] = []
    first_score = None
    for question in questions:
        results = retriever.retrieve(question.question)
        if first_score is None and results:
            first_score = results[0].score
        rows.append((question, [result.node.node_id for result in results]))
    return {
        "retrieval": score_dict(score_retrieval(rows, K)),
        "section_level": section_hits([(q, [value.rsplit("--", 1)[0] for value in ids]) for q, ids in rows]),
        "raw_score_example": first_score,
        "raw_score_meaning": "exp(-cosine distance); higher is closer, not a cosine similarity",
    }, index


def run_default_splitters(
    chunks: list[Chunk], questions: list[Question]
) -> dict[str, Any]:
    chunking = load_module2_chunking()
    sections = chunking.rebuild_sections(chunks)

    langchain_splitter = RecursiveCharacterTextSplitter()
    langchain_documents = langchain_splitter.split_documents(
        [
            LangChainDocument(page_content=text, metadata={"section": first.section})
            for first, text in sections
        ]
    )
    langchain_defaults = langchain_store("module_03_spike_langchain_defaults", langchain_documents)
    langchain_rows = []
    for question in questions:
        results = langchain_defaults.similarity_search(question.question, k=K)
        langchain_rows.append((question, [str(document.metadata["section"]) for document in results]))

    llama_splitter = SentenceSplitter()
    llama_documents = [
        LlamaDocument(
            text=text,
            metadata={"section": first.section},
            excluded_embed_metadata_keys=["section"],
            excluded_llm_metadata_keys=["section"],
        )
        for first, text in sections
    ]
    llama_default_nodes = llama_splitter.get_nodes_from_documents(llama_documents)
    for node in llama_default_nodes:
        node.excluded_embed_metadata_keys = ["section"]
        node.excluded_llm_metadata_keys = ["section"]
    llama_defaults = llama_index(llama_default_nodes, "module_03_spike_llamaindex_defaults")
    llama_retriever = llama_defaults.as_retriever(similarity_top_k=K)
    llama_rows = []
    for question in questions:
        results = llama_retriever.retrieve(question.question)
        llama_rows.append((question, [str(result.node.metadata["section"]) for result in results]))

    return {
        "baseline_79_chunks": run_langchain(chunks, questions)[0]["section_level"],
        "langchain": {
            "splitter": "RecursiveCharacterTextSplitter",
            "chunk_size_characters": langchain_splitter._chunk_size,
            "chunk_overlap_characters": langchain_splitter._chunk_overlap,
            "separators": langchain_splitter._separators,
            "chunks": len(langchain_documents),
            "section_level": section_hits(langchain_rows),
        },
        "llamaindex": {
            "splitter": "SentenceSplitter",
            "chunk_size_tokens": llama_splitter.chunk_size,
            "chunk_overlap_tokens": llama_splitter.chunk_overlap,
            "separator": llama_splitter.separator,
            "paragraph_separator": llama_splitter.paragraph_separator,
            "secondary_chunking_regex": llama_splitter.secondary_chunking_regex,
            "chunks": len(llama_default_nodes),
            "section_level": section_hits(llama_rows),
        },
    }


def main() -> int:
    chunks = load_corpus()
    questions = load_questions()
    langchain_result, _ = run_langchain(chunks, questions)
    llamaindex_result, llamaindex_index = run_llamaindex(chunks, questions)

    citation_engine = CitationQueryEngine.from_args(
        llamaindex_index,
        llm=Ollama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0),
        similarity_top_k=K,
    )

    result = {
        "corpus_chunks": len(chunks),
        "questions": len(questions),
        "answerable_questions": sum(question.answerable for question in questions),
        "models": {"embedding": EMBED_MODEL, "chat": CHAT_MODEL},
        "langchain": langchain_result,
        "llamaindex": llamaindex_result,
        "defaults": run_default_splitters(chunks, questions),
        "llamaindex_citations": {
            "available": citation_engine.__class__.__name__ == "CitationQueryEngine",
            "citation_chunk_size": DEFAULT_CITATION_CHUNK_SIZE,
            "citation_chunk_overlap": DEFAULT_CITATION_CHUNK_OVERLAP,
            "qa_prompt": CITATION_QA_TEMPLATE.template,
            "refine_prompt": CITATION_REFINE_TEMPLATE.template,
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
