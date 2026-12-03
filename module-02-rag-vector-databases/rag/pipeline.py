"""The retrieval pipeline by hand: index, retrieve, generate with numbered citations.

The prompt puts the sources first, numbered [1]..[k], and the instructions after them.
In the course's spike with llama3.2 this was the most reliable layout: a refusal sentence
in a system prompt made the model refuse too often and mix answers with refusals.
"""

import os
import re

from dotenv import load_dotenv
from litellm import completion

from rag.data import Chunk
from rag.embeddings import embed, embed_one
from rag.store import VectorStore

load_dotenv()

MODEL = os.getenv("MODEL", "ollama_chat/llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
NOT_IN_SOURCES = "NOT_IN_SOURCES"
DEFAULT_K = 4

INSTRUCTIONS = (
    "Answer the question in one to three sentences using only the sources above. "
    "End each sentence with the number of the source it comes from, like [2]. "
    f"If no source answers the question, reply with only {NOT_IN_SOURCES}."
)


def model_extra(model: str) -> dict:
    return {"api_base": OLLAMA_URL} if model.startswith("ollama") else {}


def index(store: VectorStore, chunks: list[Chunk]) -> None:
    """Embed every chunk and store it with its vector."""
    store.upsert(chunks, embed([c.text for c in chunks]))


def retrieve(store: VectorStore, question: str, k: int = DEFAULT_K) -> list[tuple[Chunk, float]]:
    return store.query(embed_one(question), k)


def format_sources(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{n}] ({c.lesson_title} > {c.heading})\n{c.text}" for n, c in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[Chunk], instructions: str = INSTRUCTIONS) -> list[dict]:
    content = f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}\n\n{instructions}"
    return [{"role": "user", "content": content}]


def generate(question: str, chunks: list[Chunk], model: str = MODEL) -> str:
    response = completion(
        model=model, messages=build_messages(question, chunks), temperature=0, **model_extra(model)
    )
    return (response.choices[0].message.content or "").strip()


def cited_numbers(answer: str) -> list[int]:
    """Source numbers the answer cites, in order of first appearance. Handles [1] and [1, 3]."""
    seen: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for number in (int(n) for n in group.split(",")):
            if number not in seen:
                seen.append(number)
    return seen


def is_refusal(answer: str) -> bool:
    return NOT_IN_SOURCES in answer


def answer(store: VectorStore, question: str, k: int = DEFAULT_K) -> tuple[str, list[tuple[Chunk, float]]]:
    """Retrieve, then generate. Returns the answer and the numbered hits it may cite."""
    hits = retrieve(store, question, k)
    return generate(question, [chunk for chunk, _ in hits]), hits
