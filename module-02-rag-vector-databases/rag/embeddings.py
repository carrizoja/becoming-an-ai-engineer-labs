"""Embeddings through LiteLLM. Default: Ollama `nomic-embed-text` (768 dimensions, free, local).

Override with EMBED_MODEL, for example EMBED_MODEL=openai/text-embedding-3-small.
The corpus and the questions must always be embedded with the same model.
"""

import os

from dotenv import load_dotenv
from litellm import embedding

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "ollama/nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
_EXTRA = {"api_base": OLLAMA_URL} if EMBED_MODEL.startswith("ollama") else {}

Vector = list[float]


def embed(texts: list[str], batch_size: int = 32) -> list[Vector]:
    """Embed texts in batches and return one vector per text, in order."""
    vectors: list[Vector] = []
    for start in range(0, len(texts), batch_size):
        response = embedding(model=EMBED_MODEL, input=texts[start : start + batch_size], **_EXTRA)
        vectors.extend(item["embedding"] for item in response.data)
    return vectors


def embed_one(text: str) -> Vector:
    return embed([text])[0]
