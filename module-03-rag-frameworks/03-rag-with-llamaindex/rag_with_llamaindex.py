"""RAG with LlamaIndex: Module 2's 79 chunks as TextNodes in Chroma, CitationQueryEngine with two prompts.

Run (Ollama, free):  uv run module-03-rag-frameworks/03-rag-with-llamaindex/rag_with_llamaindex.py
Retrieval only:      SKIP_ANSWERS=1 uv run module-03-rag-frameworks/03-rag-with-llamaindex/rag_with_llamaindex.py

Needs `ollama pull nomic-embed-text` and `ollama pull llama3.2`. No Docker: Chroma runs in this process.
With your own key, swap OllamaEmbedding and Ollama for another provider package (for example
llama-index-llms-openai); the numbers below are the Ollama ones.

The engine answers every question twice: first with LlamaIndex's built-in citation prompt, then with
Module 2's instructions. The chunks, questions, judge, and scoring code are Module 2's own, imported
through bootstrap.py, so the only differences are LlamaIndex's and the prompt's.
"""

import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Module 3's bootstrap
import bootstrap  # noqa: E402  puts Module 2's `rag` package on the import path

import chromadb  # noqa: E402
from llama_index.core import StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.prompts import PromptTemplate  # noqa: E402
from llama_index.core.query_engine import CitationQueryEngine  # noqa: E402
from llama_index.core.query_engine.citation_query_engine import CITATION_QA_TEMPLATE  # noqa: E402
from llama_index.core.schema import NodeWithScore, TextNode  # noqa: E402
from llama_index.embeddings.ollama import OllamaEmbedding  # noqa: E402
from llama_index.llms.ollama import Ollama  # noqa: E402
from llama_index.vector_stores.chroma import ChromaVectorStore  # noqa: E402

from rag.data import Chunk, load_corpus, load_questions  # noqa: E402
from rag.evaluation import score_retrieval  # noqa: E402
from rag.pipeline import DEFAULT_K, INSTRUCTIONS, OLLAMA_URL  # noqa: E402

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
K_RETRIEVAL = 5
K_ANSWER = DEFAULT_K  # 4, as in Module 2
DEFAULT_QUESTION = "Which temperature should I use when extracting data from text?"
METADATA_KEYS = ["chunk_id", "lesson_title", "heading"]

# Module 2's published results with the same chunks, questions, models, and k
# (lesson "Evaluating RAG"; faithfulness is one run, judged by llama3.2).
BASELINE = {"recall": 0.75, "hits": 14, "total": 18, "faithful": 7, "judged": 17, "refused": 1}

# Module 2's layout and instructions. LlamaIndex fills {context_str} with its own "Source 1:" blocks,
# so the sources are numbered the framework's way, without Module 2's "(lesson > heading)" line.
MODULE_2_PROMPT = PromptTemplate("Sources:\n\n{context_str}\n\nQuestion: {query_str}\n\n" + INSTRUCTIONS)
PROMPTS = {"built-in": CITATION_QA_TEMPLATE, "Module 2": MODULE_2_PROMPT}


def to_node(chunk: Chunk) -> TextNode:
    """Keep the metadata out of the embedded text, so the vectors match Module 2's (see exercise 01)."""
    return TextNode(
        text=chunk.text,
        id_=chunk.id,
        metadata={"chunk_id": chunk.id, "lesson_title": chunk.lesson_title, "heading": chunk.heading},
        excluded_embed_metadata_keys=METADATA_KEYS,
        excluded_llm_metadata_keys=METADATA_KEYS,
    )


def main() -> int:
    chunks = load_corpus()
    by_id = {chunk.id: chunk for chunk in chunks}
    questions = load_questions()
    evaluation = bootstrap.load_module2_evaluation()  # Module 2's judge, not a copy of it

    def to_chunks(sources: list[NodeWithScore]) -> list[Chunk]:
        # Citation nodes get new ids, one per "Source n", but keep the metadata of the chunk they came from.
        return [by_id[source.node.metadata["chunk_id"]] for source in sources]

    try:
        # 1. Index: Chroma with cosine distance; LlamaIndex embeds each node and stores it under the chunk's id.
        started = time.perf_counter()
        collection = chromadb.EphemeralClient().get_or_create_collection(
            "module_03_llamaindex", configuration={"hnsw": {"space": "cosine"}}
        )
        index = VectorStoreIndex(
            [to_node(chunk) for chunk in chunks],
            storage_context=StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=collection)),
            embed_model=OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_URL),
        )
        print(f"1. Indexed {len(chunks)} TextNodes with {EMBED_MODEL} in Chroma (cosine) "
              f"in {time.perf_counter() - started:.1f}s")

        # 2. Raw scores: LlamaIndex's Chroma integration turns the cosine distance into exp(-distance).
        #    Higher is closer, but it is not a cosine similarity: that is 1 - distance = 1 + ln(score).
        print(f"\n2. Question: {DEFAULT_QUESTION}\n   Top {K_ANSWER}: LlamaIndex's score = exp(-distance), "
              "then cosine similarity = 1 + ln(score)")
        for n, result in enumerate(index.as_retriever(similarity_top_k=K_ANSWER).retrieve(DEFAULT_QUESTION), start=1):
            print(f"   [{n}] score {result.score:.3f}  similarity {1 + math.log(result.score):.3f}  "
                  f"{result.node.metadata['lesson_title']} > {result.node.metadata['heading']}")

        # 3. Retrieval quality, scored by Module 2's own function.
        retriever = index.as_retriever(similarity_top_k=K_RETRIEVAL)
        rows = [(q, [r.node.node_id for r in retriever.retrieve(q.question)]) for q in questions]
        retrieval = score_retrieval(rows, K_RETRIEVAL)
        print(f"\n3. Retrieval over {len(questions)} questions: recall@{K_RETRIEVAL} {retrieval.recall:.2f}, "
              f"hit@{K_RETRIEVAL} {retrieval.hits}/{retrieval.total}")
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed ({EMBED_MODEL}): {error}", file=sys.stderr)
        return 1

    results: dict[str, Counter[str]] = {name: Counter() for name in PROMPTS}
    if os.getenv("SKIP_ANSWERS"):
        print("\n4. Answers skipped (SKIP_ANSWERS is set)")
    else:
        # LlamaIndex's default context_window=-1 asks Ollama for the model's maximum (131,072 tokens for
        # llama3.2): a 24 GB load that spills onto the CPU, and the judge, which asks for Ollama's default,
        # may trigger a reload in between. 4096 is Ollama's default, the window Module 2 answered with.
        llm = Ollama(model=CHAT_MODEL, temperature=0, base_url=OLLAMA_URL, request_timeout=120, context_window=4096)
        for step, (name, prompt) in enumerate(PROMPTS.items(), start=4):
            # CitationQueryEngine retrieves, splits each node into numbered "Source n" blocks, and answers.
            engine = CitationQueryEngine.from_args(
                index, llm=llm, similarity_top_k=K_ANSWER, citation_qa_template=prompt
            )
            print(f"\n{step}. CitationQueryEngine with the {name} prompt: answers by {CHAT_MODEL} "
                  f"(top {K_ANSWER} chunks), judged by {evaluation.JUDGE_MODEL}\n")
            try:
                for number, question in enumerate(questions, start=1):
                    response = engine.query(question.question)
                    answer = str(response).strip()
                    verdict, detail = evaluation.assess(question, answer, to_chunks(response.source_nodes))
                    results[name][verdict] += 1
                    print(f"{number:>2}. {verdict:<15} {question.question}", flush=True)
                    print(f"    answer: {' '.join(answer.split())[:200]}")
                    if detail:
                        print(f"    why:    {detail}", flush=True)
            except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
                print(f"Request failed ({CHAT_MODEL}): {error}", file=sys.stderr)
                return 1
            print("\n   Summary: " + ", ".join(f"{verdict} {count}" for verdict, count in results[name].most_common()))

    def ratio(a: int, b: int) -> str:
        return f"{a}/{b}"

    def faithfulness(counts: Counter[str]) -> str:
        judged = counts["faithful"] + counts["unfaithful"]
        return ratio(counts["faithful"], judged) if judged else "not measured"

    def refusals(counts: Counter[str]) -> str:
        return ratio(counts["correct refusal"], 1) if counts else "not measured"

    print("\n6. LlamaIndex next to the Module 2 baseline\n")
    print(f"   {'metric':<26} {'Module 2':>9} {'built-in':>9} {'Module 2 prompt':>16}")
    print(f"   {'recall@5':<26} {BASELINE['recall']:>9.2f} {retrieval.recall:>9.2f} {retrieval.recall:>16.2f}")
    hits = ratio(retrieval.hits, retrieval.total)
    print(f"   {'hit@5':<26} {ratio(BASELINE['hits'], BASELINE['total']):>9} {hits:>9} {hits:>16}")
    print(f"   {'faithfulness':<26} {ratio(BASELINE['faithful'], BASELINE['judged']):>9} "
          f"{faithfulness(results['built-in']):>9} {faithfulness(results['Module 2']):>16}")
    print(f"   {'refused the unanswerable':<26} {ratio(BASELINE['refused'], 1):>9} "
          f"{refusals(results['built-in']):>9} {refusals(results['Module 2']):>16}")
    print("\n   Retrieval is the same for both prompts: they only change what the model is told. Faithfulness is")
    print("   one run with a small, noisy judge: compare it loosely, and spot-check a few verdicts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
