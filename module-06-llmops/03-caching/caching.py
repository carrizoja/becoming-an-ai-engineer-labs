"""Cache the agent three ways and see what each one saves, and what one gets wrong.

The agent is Module 4's `create_agent` agent (llama3.1:8b, temperature 0) with `search_course`
from Module 5's course server over stdio. The script runs four parts:
1. LangChain's SQLite cache on the model calls, two passes: only each question's first model
   call hits, and the cache keys show why the second one misses;
2. an exact answer cache keyed on the normalized question, two passes;
3. an embedding cache for the questions' embeddings, two passes;
4. a semantic cache over the stored answers: a paraphrase hits correctly, and a question about
   Spanish text gets the cached answer about English text, with the similarity that caused it.

Every cache lives in a temporary folder and is gone when the script ends.

Run from the repository root (needs Ollama; about 3 minutes on a laptop GPU):
    uv run module-06-llmops/03-caching/caching.py
    MAX_QUESTIONS=3 uv run module-06-llmops/03-caching/caching.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The server process inherits this environment; keep LiteLLM off its stdout.
os.environ.setdefault("LITELLM_LOG", "ERROR")

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import bootstrap  # noqa: E402

MODEL = os.getenv("MODEL", "llama3.1:8b")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "0"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.95"))
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# Part 4's lookups. The first two mean the same as a stored question; the third does not.
PARAPHRASE = "Which temperature should I use for classification or extraction?"
WRONG_HIT = "Roughly how many characters is one token of Spanish text?"
UNRELATED = "Which temperature should I use for brainstorming or creative writing?"


# ---------------------------------------------------------------- caches


def normalize(question: str) -> str:
    """The exact cache's key: case, spacing, and trailing punctuation do not change the question."""
    return re.sub(r"\s+", " ", question).strip().rstrip("?!. ").casefold()


class AnswerCache:
    """Final answers keyed on the normalized question, in SQLite."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists answers (key text primary key, question text, answer text)")
        self.hits = self.misses = 0

    def get(self, question: str) -> str | None:
        row = self.db.execute("select answer from answers where key = ?", (normalize(question),)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return row[0]

    def put(self, question: str, answer: str) -> None:
        self.db.execute("insert or replace into answers values (?, ?, ?)", (normalize(question), question, answer))
        self.db.commit()

    def items(self) -> list[tuple[str, str]]:
        return self.db.execute("select question, answer from answers order by rowid").fetchall()


class EmbeddingCache:
    """Embeddings keyed on a hash of the model and the exact text, in SQLite."""

    def __init__(self, path: Path, embed: Callable[[list[str]], list[list[float]]], model: str):
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists embeddings (key text primary key, vector text)")
        self.embed, self.model = embed, model
        self.hits = self.misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    def get_many(self, texts: list[str]) -> list[list[float]]:
        found: dict[str, list[float]] = {}
        for text in texts:
            row = self.db.execute("select vector from embeddings where key = ?", (self._key(text),)).fetchone()
            if row:
                found[text] = json.loads(row[0])
        missing = [text for text in dict.fromkeys(texts) if text not in found]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            for text, vector in zip(missing, self.embed(missing)):
                self.db.execute("insert or replace into embeddings values (?, ?)", (self._key(text), json.dumps(vector)))
                found[text] = vector
            self.db.commit()
        return [found[text] for text in texts]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


@dataclass
class SemanticHit:
    question: str
    similarity: float
    cached_question: str
    cached_answer: str
    hit: bool


class SemanticCache:
    """Answers stored by question embedding; a lookup returns the most similar stored question's
    answer when the similarity reaches the threshold. It cannot tell a paraphrase from a question
    that differs in one word that matters."""

    def __init__(self, embeddings: EmbeddingCache, threshold: float):
        self.embeddings, self.threshold = embeddings, threshold
        self.entries: list[tuple[str, str, list[float]]] = []

    def add_many(self, items: list[tuple[str, str]]) -> None:
        vectors = self.embeddings.get_many([question for question, _ in items])
        self.entries.extend((question, answer, vector) for (question, answer), vector in zip(items, vectors))

    def lookup(self, question: str) -> SemanticHit:
        vector = self.embeddings.get_many([question])[0]
        similarity, cached_question, cached_answer = max(
            ((cosine(vector, stored), stored_question, answer) for stored_question, answer, stored in self.entries),
            key=lambda item: item[0])
        return SemanticHit(question, similarity, cached_question, cached_answer, similarity >= self.threshold)


def key_differences(a: Any, b: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Every place two JSON values differ, as (path, value in a, value in b); a missing key is None."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [difference for key in sorted(a.keys() | b.keys(), key=str)
                for difference in key_differences(a.get(key), b.get(key), f"{path}.{key}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [difference for index, (x, y) in enumerate(zip(a, b))
                for difference in key_differences(x, y, f"{path}[{index}]")]
    return [] if a == b else [(path, a, b)]


# ---------------------------------------------------------------- the agent


def answer_text(messages: list) -> str:
    content = messages[-1].content
    if isinstance(content, list):
        content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return str(content).strip()


async def with_agent(work):
    """Start the course server, build the agent, and run `work(ask)`, where `ask(question)` answers."""
    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langchain_ollama import ChatOllama

    module4, _ = bootstrap.load_module4()
    model = ChatOllama(model=MODEL, base_url=module4.OLLAMA_URL, temperature=0)
    client = MultiServerMCPClient({"course": {"transport": "stdio", "command": sys.executable,
                                              "args": [str(bootstrap.COURSE_SERVER)],
                                              "env": {**os.environ, "LOG_LEVEL": "WARNING"}}})
    async with client.session("course") as session:
        agent = create_agent(model=model, tools=await load_mcp_tools(session), system_prompt=module4.SYSTEM_PROMPT)

        async def ask(question: str) -> tuple[str, int]:
            result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]},
                                         config={"recursion_limit": module4.MAX_STEPS * 2 + 1})
            calls = sum(1 for message in result["messages"] if message.type == "ai")
            return answer_text(result["messages"]), calls

        return await work(ask)


def timed(passes: list[list[float]]) -> list[float]:
    return [round(statistics.mean(seconds), 3) for seconds in passes]


# ---------------------------------------------------------------- the four parts


def model_cache_part(questions: list[str], folder: Path) -> dict[str, Any]:
    from langchain_community.cache import SQLiteCache
    from langchain_core.globals import set_llm_cache

    # langchain-community warns on every cache read about a default that changes in a later version;
    # the cache here holds only this run's messages.
    warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")
    database = folder / "model-cache.db"
    set_llm_cache(SQLiteCache(database_path=str(database)))

    def rows() -> int:
        with sqlite3.connect(database) as connection:
            return connection.execute("select count(*) from full_llm_cache").fetchone()[0]

    async def work(ask):
        passes = []
        for _ in range(2):
            before, seconds, answers, calls = rows(), [], [], 0
            for question in questions:
                started = time.perf_counter()
                answer, model_calls = await ask(question)
                seconds.append(time.perf_counter() - started)
                answers.append(answer)
                calls += model_calls
            misses = rows() - before  # every miss stores a new entry
            passes.append({"seconds": seconds, "answers": answers, "model_calls": calls, "misses": misses})
        return passes

    try:
        passes = asyncio.run(with_agent(work))
    finally:
        set_llm_cache(None)

    # The second model call of the first question, as stored in each pass: same question, different key.
    with sqlite3.connect(database) as connection:
        keys = [json.loads(prompt) for (prompt,) in connection.execute(
            "select prompt from full_llm_cache where prompt like ? and prompt like '%ToolMessage%' order by rowid",
            (f"%{questions[0]}%",))]
    differences = key_differences(keys[0], keys[1]) if len(keys) >= 2 else []
    return {
        "seconds_per_question": timed([p["seconds"] for p in passes]),
        "model_calls": [p["model_calls"] for p in passes],
        "hits": [p["model_calls"] - p["misses"] for p in passes],
        "answers_equal": f"{sum(a == b for a, b in zip(passes[0]['answers'], passes[1]['answers']))}/{len(questions)}",
        "second_call_key_differences": [{"path": path, "first_pass": a, "second_pass": b} for path, a, b in differences],
    }


def answer_cache_part(questions: list[str], folder: Path) -> tuple[dict[str, Any], AnswerCache]:
    cache = AnswerCache(folder / "answers.db")

    async def work(ask):
        passes = []
        for _ in range(2):
            seconds, answers = [], []
            for question in questions:
                started = time.perf_counter()
                answer = cache.get(question)
                if answer is None:
                    answer, _ = await ask(question)
                    cache.put(question, answer)
                seconds.append(time.perf_counter() - started)
                answers.append(answer)
            passes.append({"seconds": seconds, "answers": answers})
        return passes

    passes = asyncio.run(with_agent(work))
    return {
        "seconds_per_question": timed([p["seconds"] for p in passes]),
        "hits": cache.hits, "misses": cache.misses,
        "answers_equal": f"{sum(a == b for a, b in zip(passes[0]['answers'], passes[1]['answers']))}/{len(questions)}",
    }, cache


def embedding_cache_part(questions: list[str], folder: Path) -> tuple[dict[str, Any], EmbeddingCache]:
    from rag.embeddings import EMBED_MODEL, embed

    cache = EmbeddingCache(folder / "embeddings.db", embed, EMBED_MODEL)
    seconds = []
    for _ in range(2):
        started = time.perf_counter()
        cache.get_many(questions)
        seconds.append(round(time.perf_counter() - started, 4))
    return {"model": EMBED_MODEL, "seconds_per_pass": seconds, "hits": cache.hits, "misses": cache.misses}, cache


def semantic_part(answers: AnswerCache, embeddings: EmbeddingCache) -> dict[str, Any]:
    cache = SemanticCache(embeddings, THRESHOLD)
    cache.add_many(answers.items())
    lookups = [cache.lookup(question) for question in (PARAPHRASE, WRONG_HIT, UNRELATED)]

    async def work(ask):
        return (await ask(WRONG_HIT))[0]

    actual = asyncio.run(with_agent(work))  # what the agent says when the cache is not consulted
    return {"threshold": THRESHOLD, "lookups": [lookup.__dict__ | {"similarity": round(lookup.similarity, 4)}
                                                for lookup in lookups],
            "wrong_hit_actual_answer": actual}


# ---------------------------------------------------------------- report


def short(text: str, width: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def main() -> int:
    from rag.data import load_questions

    questions = [question.question for question in load_questions()][: MAX_QUESTIONS or None]
    if WRONG_HIT.replace("Spanish", "English") not in questions or PARAPHRASE.replace(
            "classification or extraction", "extraction or classification") not in questions:
        print("Part 4 needs all 19 questions; with MAX_QUESTIONS it may find no close match.", flush=True)
    results: dict[str, Any] = {"model": MODEL, "questions": len(questions)}
    with tempfile.TemporaryDirectory(prefix="module-06-caches-") as folder_name:
        folder = Path(folder_name)

        print("1. LangChain's model cache, two passes", flush=True)
        model_cache = results["model_cache"] = model_cache_part(questions, folder)
        print(f"   seconds per question {model_cache['seconds_per_question']}, model calls {model_cache['model_calls']}, "
              f"hits {model_cache['hits']}, answers equal {model_cache['answers_equal']}")
        print("   The second model call misses on every pass. Its key differs between passes at:")
        for difference in model_cache["second_call_key_differences"]:
            print(f"     {difference['path']}: {difference['first_pass']!r} -> {difference['second_pass']!r}")

        print("2. Exact answer cache, two passes", flush=True)
        answer_cache, answers = answer_cache_part(questions, folder)
        results["answer_cache"] = answer_cache
        print(f"   seconds per question {answer_cache['seconds_per_question']}, hits {answer_cache['hits']}, "
              f"misses {answer_cache['misses']}, answers equal {answer_cache['answers_equal']}")

        print("3. Embedding cache, two passes", flush=True)
        embedding_cache, embeddings = embedding_cache_part(questions, folder)
        results["embedding_cache"] = embedding_cache
        print(f"   seconds per pass {embedding_cache['seconds_per_pass']}, hits {embedding_cache['hits']}, "
              f"misses {embedding_cache['misses']}")

        print(f"4. Semantic cache, threshold {THRESHOLD}", flush=True)
        semantic = results["semantic_cache"] = semantic_part(answers, embeddings)
        for lookup in semantic["lookups"]:
            print(f"   {'HIT ' if lookup['hit'] else 'miss'} {lookup['similarity']:.4f}  {lookup['question']}")
            print(f"        closest: {lookup['cached_question']}")
        wrong = semantic["lookups"][1]
        if wrong["hit"]:
            print(f"   Wrong hit: asked about Spanish, served the answer about English text:\n"
                  f"     cached: {short(wrong['cached_answer'])}\n"
                  f"     actual: {short(semantic['wrong_hit_actual_answer'])}")
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_PATH.relative_to(MODULE_6.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
