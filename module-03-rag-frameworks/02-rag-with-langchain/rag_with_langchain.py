"""RAG with LangChain: Module 2's 79 chunks in Chroma, a retrieve-then-answer chain, and Module 2's scores.

Run (Ollama, free):  uv run module-03-rag-frameworks/02-rag-with-langchain/rag_with_langchain.py
Retrieval only:      SKIP_ANSWERS=1 uv run module-03-rag-frameworks/02-rag-with-langchain/rag_with_langchain.py

Needs `ollama pull nomic-embed-text` and `ollama pull llama3.2`. No Docker: Chroma runs in this process.
With your own key, swap OllamaEmbeddings and ChatOllama for another provider package (for example
langchain-openai); the numbers below are the Ollama ones.

Only the framework changes: the chunks, the questions, the prompt text, the judge, and the scoring
code are Module 2's own, imported through bootstrap.py, so every difference from the baseline is
LangChain's doing.
"""

import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Module 3's bootstrap
import bootstrap  # noqa: E402  puts Module 2's `rag` package on the import path

from langchain_chroma import Chroma  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough  # noqa: E402
from langchain_ollama import ChatOllama, OllamaEmbeddings  # noqa: E402

from rag.data import Chunk, load_corpus, load_questions  # noqa: E402
from rag.evaluation import score_retrieval  # noqa: E402
from rag.pipeline import DEFAULT_K, INSTRUCTIONS, OLLAMA_URL, build_messages, format_sources  # noqa: E402

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
K_RETRIEVAL = 5
K_ANSWER = DEFAULT_K  # 4, as in Module 2
DEFAULT_QUESTION = "Which temperature should I use when extracting data from text?"

# Module 2's published results with the same chunks, questions, models, and k
# (lesson "Evaluating RAG"; faithfulness is one run, judged by llama3.2).
BASELINE = {"recall": 0.75, "hits": 14, "total": 18, "faithful": 7, "judged": 17}

# Module 2's prompt, word for word: the sources, then the question, then the instructions.
PROMPT = ChatPromptTemplate.from_messages(
    [("human", "Sources:\n\n{sources}\n\nQuestion: {question}\n\n{instructions}")]
).partial(instructions=INSTRUCTIONS)


def to_document(chunk: Chunk) -> Document:
    """The chunk text is what gets embedded; LangChain keeps the metadata beside it, not inside it."""
    return Document(
        page_content=chunk.text,
        metadata={"chunk_id": chunk.id, "lesson_title": chunk.lesson_title, "heading": chunk.heading},
    )


def main() -> int:
    chunks = load_corpus()
    by_id = {chunk.id: chunk for chunk in chunks}
    questions = load_questions()
    evaluation = bootstrap.load_module2_evaluation()  # Module 2's judge, not a copy of it

    def to_chunks(documents: list[Document]) -> list[Chunk]:
        return [by_id[document.metadata["chunk_id"]] for document in documents]

    same_prompt = PROMPT.format_messages(question="Q?", sources=format_sources(chunks[:2]))[0].content
    if same_prompt != build_messages("Q?", chunks[:2])[0]["content"]:
        print("The LangChain prompt no longer matches Module 2's prompt text.", file=sys.stderr)
        return 1

    try:
        # 1. Index: Chroma with cosine distance, and each chunk's own id, so retrieved ids match the labels.
        started = time.perf_counter()
        store = Chroma(
            collection_name="module_03_langchain",
            embedding_function=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        store.add_documents([to_document(chunk) for chunk in chunks], ids=[chunk.id for chunk in chunks])
        print(f"1. Indexed {len(chunks)} Documents with {EMBED_MODEL} in Chroma (cosine) "
              f"in {time.perf_counter() - started:.1f}s")

        # 2. Raw scores: Chroma returns a distance (lower is closer); Module 2 printed a similarity.
        print(f"\n2. Question: {DEFAULT_QUESTION}\n   Top {K_ANSWER}: Chroma's raw score, then cosine similarity = 1 - distance")
        for n, (document, distance) in enumerate(
            store.similarity_search_with_score(DEFAULT_QUESTION, k=K_ANSWER), start=1
        ):
            print(f"   [{n}] distance {distance:.3f}  similarity {1 - distance:.3f}  "
                  f"{document.metadata['lesson_title']} > {document.metadata['heading']}")

        # 3. Retrieval quality, scored by Module 2's own function.
        retriever = store.as_retriever(search_kwargs={"k": K_RETRIEVAL})
        rows = [(q, [d.metadata["chunk_id"] for d in retriever.invoke(q.question)]) for q in questions]
        retrieval = score_retrieval(rows, K_RETRIEVAL)
        print(f"\n3. Retrieval over {len(questions)} questions: recall@{K_RETRIEVAL} {retrieval.recall:.2f}, "
              f"hit@{K_RETRIEVAL} {retrieval.hits}/{retrieval.total}")
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed ({EMBED_MODEL}): {error}", file=sys.stderr)
        return 1

    counts: Counter[str] = Counter()
    if os.getenv("SKIP_ANSWERS"):
        print("\n4. Answers skipped (SKIP_ANSWERS is set)")
    else:
        # 4. Retrieve, then answer: the retrieved Documents travel with the answer, so citations can be checked.
        chain = RunnableParallel(
            question=RunnablePassthrough(),
            documents=store.as_retriever(search_kwargs={"k": K_ANSWER}),
        ) | RunnablePassthrough.assign(
            answer=RunnableLambda(lambda x: {"question": x["question"], "sources": format_sources(to_chunks(x["documents"]))})
            | PROMPT
            | ChatOllama(model=CHAT_MODEL, temperature=0, base_url=OLLAMA_URL)
            | StrOutputParser()
        )
        print(f"\n4. Answers by {CHAT_MODEL} (top {K_ANSWER} chunks), judged by {evaluation.JUDGE_MODEL}\n")
        try:
            for number, question in enumerate(questions, start=1):
                result = chain.invoke(question.question)
                answer = result["answer"].strip()
                verdict, detail = evaluation.assess(question, answer, to_chunks(result["documents"]))
                counts[verdict] += 1
                print(f"{number:>2}. {verdict:<15} {question.question}", flush=True)
                print(f"    answer: {' '.join(answer.split())[:200]}")
                if detail:
                    print(f"    why:    {detail}", flush=True)
        except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
            print(f"Request failed ({CHAT_MODEL}): {error}", file=sys.stderr)
            return 1
        print("\n   Summary: " + ", ".join(f"{name} {count}" for name, count in counts.most_common()))

    judged = counts["faithful"] + counts["unfaithful"]
    faithfulness = f"{counts['faithful']}/{judged}" if judged else "not measured"
    print("\n5. LangChain next to the Module 2 baseline\n")
    print(f"   {'metric':<14} {'Module 2':>9} {'LangChain':>10}")
    print(f"   {'recall@5':<14} {BASELINE['recall']:>9.2f} {retrieval.recall:>10.2f}")
    print(f"   {'hit@5':<14} {str(BASELINE['hits']) + '/' + str(BASELINE['total']):>9} "
          f"{str(retrieval.hits) + '/' + str(retrieval.total):>10}")
    print(f"   {'faithfulness':<14} {str(BASELINE['faithful']) + '/' + str(BASELINE['judged']):>9} {faithfulness:>10}")
    print("\n   Retrieval is deterministic for the same embeddings. Faithfulness is one run with a small, noisy judge:")
    print("   compare it loosely, and spot-check a few verdicts against the cited chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
