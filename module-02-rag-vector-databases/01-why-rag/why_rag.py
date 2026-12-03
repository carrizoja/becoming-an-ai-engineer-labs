"""Why RAG: ask questions about this course without and with retrieved context, side by side.

Run (Ollama, free):      uv run module-02-rag-vector-databases/01-why-rag/why_rag.py
Hosted model, own key:   MODEL=openai/gpt-4.1-mini EMBED_MODEL=openai/text-embedding-3-small uv run ...

No Docker: the retrieval step uses Chroma inside this process.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the shared `rag` package

from litellm import completion

from rag.adapters.chroma_store import ChromaStore
from rag.data import load_corpus
from rag.pipeline import MODEL, answer, index, model_extra

# Questions only this course's lessons can answer precisely, plus one it cannot answer at all.
QUESTIONS = [
    "In this course, which temperature does the lesson recommend for extraction tasks?",
    "What does the course's testing-prompts exercise do when the pass rate is below the threshold?",
    "Which vector database does the course recommend for production?",
]


def ask_without_context(question: str) -> str:
    response = completion(
        model=MODEL,
        messages=[{"role": "user", "content": f"Answer in one to three sentences. {question}"}],
        temperature=0,
        **model_extra(MODEL),
    )
    return (response.choices[0].message.content or "").strip()


def main() -> int:
    try:
        store = ChromaStore()
        index(store, load_corpus())
        for question in QUESTIONS:
            closed_book = ask_without_context(question)
            grounded, hits = answer(store, question)
            print(f"Q: {question}")
            print(f"  Without context: {closed_book}")
            print(f"  With context:    {grounded}")
            print("  Retrieved:       " + "; ".join(f"[{n}] {c.heading}" for n, (c, _) in enumerate(hits, 1)))
            print()
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request failed: {error}", file=sys.stderr)
        return 1
    print("Without context the model answers from its training data: fluent, but it cannot know")
    print("what this course says. With context it answers from the lessons and cites them. It is told")
    print("to reply NOT_IN_SOURCES when the lessons do not cover the question; check whether it did.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
