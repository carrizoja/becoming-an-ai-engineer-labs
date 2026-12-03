"""Embed a few sentences and rank them by meaning, not by shared words.

Run (Ollama, free):      uv run module-00-foundations/03-embeddings-at-a-glance/similarity.py
Run (hosted, own key):   EMBEDDING_MODEL=openai/text-embedding-3-small uv run module-00-foundations/03-embeddings-at-a-glance/similarity.py
"""

import math
import os
import sys

from dotenv import load_dotenv
from litellm import embedding

load_dotenv()

# Embedding models are separate from chat models. nomic-embed-text runs on Ollama for free.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "ollama/nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QUERY = os.getenv("QUERY", "How do I get my money back?")
DOCUMENTS = [
    "Refunds are issued to the original payment method within 5 business days.",
    "You can return an item for a full reimbursement if it arrives damaged.",
    "Our office is closed on public holidays.",
    "Money can't buy happiness, but it can buy coffee.",
    "Reset your password from the account settings page.",
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main() -> int:
    extra = {"api_base": OLLAMA_URL} if EMBEDDING_MODEL.startswith("ollama") else {}
    try:
        response = embedding(model=EMBEDDING_MODEL, input=[QUERY, *DOCUMENTS], **extra)
    except Exception as error:  # Shown as-is on purpose: reading provider errors is part of the lesson.
        print(f"Request to {EMBEDDING_MODEL} failed: {error}", file=sys.stderr)
        return 1

    vectors = [item["embedding"] for item in response.data]
    query_vector, document_vectors = vectors[0], vectors[1:]
    print(f"Model: {EMBEDDING_MODEL}  ({len(query_vector)} dimensions per vector)")
    print(f"First values of the query vector: {[round(v, 3) for v in query_vector[:5]]}\n")
    print(f"Query: {QUERY}\n")

    ranked = sorted(
        ((cosine_similarity(query_vector, vector), text) for vector, text in zip(document_vectors, DOCUMENTS)),
        reverse=True,
    )
    for score, text in ranked:
        print(f"  {score:.3f}  {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
