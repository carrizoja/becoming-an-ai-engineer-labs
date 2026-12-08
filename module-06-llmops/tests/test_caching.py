"""Exercise 03: the caches and the key comparison. No Ollama: embeddings are fake vectors."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_6 = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("caching_exercise", MODULE_6 / "03-caching" / "caching.py")
assert spec is not None and spec.loader is not None
exercise = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exercise
spec.loader.exec_module(exercise)

VECTORS = {
    "Which temperature for extraction?": [1.0, 0.0, 0.0],
    "Which temperature for extraction, please?": [0.99, 0.1, 0.0],
    "Tokens in English text?": [0.0, 1.0, 0.0],
    "Tokens in Spanish text?": [0.0, 1.0, 0.01],
    "Something else?": [0.0, 0.0, 1.0],
}


class FakeEmbed:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [VECTORS[text] for text in texts]


def test_normalize_ignores_case_spacing_and_trailing_punctuation():
    assert exercise.normalize("  What is a  TOKEN? ") == exercise.normalize("what is a token") == "what is a token"
    assert exercise.normalize("What is a token?") != exercise.normalize("What is a tokenizer?")


def test_answer_cache_hits_on_the_normalized_question(tmp_path):
    cache = exercise.AnswerCache(tmp_path / "answers.db")
    assert cache.get("What is a token?") is None
    cache.put("What is a token?", "A subword unit [1].")
    assert cache.get("what is a token") == "A subword unit [1]."
    assert (cache.hits, cache.misses) == (1, 1)
    assert cache.items() == [("What is a token?", "A subword unit [1].")]


def test_embedding_cache_embeds_each_text_once(tmp_path):
    embed = FakeEmbed()
    cache = exercise.EmbeddingCache(tmp_path / "embeddings.db", embed, "fake-model")
    texts = ["Tokens in English text?", "Something else?"]
    assert cache.get_many(texts) == [VECTORS[text] for text in texts]
    assert cache.get_many(texts) == [VECTORS[text] for text in texts]
    assert embed.calls == [texts]
    assert (cache.hits, cache.misses) == (2, 2)


def test_embedding_cache_keys_on_the_model(tmp_path):
    embed = FakeEmbed()
    exercise.EmbeddingCache(tmp_path / "e.db", embed, "model-a").get_many(["Something else?"])
    exercise.EmbeddingCache(tmp_path / "e.db", embed, "model-b").get_many(["Something else?"])
    assert len(embed.calls) == 2


def test_semantic_cache_serves_a_paraphrase_and_a_wrong_answer_alike(tmp_path):
    embeddings = exercise.EmbeddingCache(tmp_path / "e.db", FakeEmbed(), "fake")
    cache = exercise.SemanticCache(embeddings, threshold=0.95)
    cache.add_many([("Which temperature for extraction?", "Low, near 0."),
                    ("Tokens in English text?", "About four characters per token.")])

    paraphrase = cache.lookup("Which temperature for extraction, please?")
    assert paraphrase.hit and paraphrase.cached_answer == "Low, near 0."

    wrong = cache.lookup("Tokens in Spanish text?")
    assert wrong.hit and wrong.cached_question == "Tokens in English text?"
    assert wrong.similarity == pytest.approx(0.99995, abs=1e-4)

    unrelated = cache.lookup("Something else?")
    assert not unrelated.hit and unrelated.similarity == pytest.approx(0.0)


def test_key_differences_names_each_changed_or_added_field():
    first = [{"kwargs": {"usage_metadata": {"input_tokens": 252}}},
             {"kwargs": {"content": [{"type": "text", "id": "lc_a"}]}}]
    second = [{"kwargs": {"usage_metadata": {"input_tokens": 252, "total_cost": 0}}},
              {"kwargs": {"content": [{"type": "text", "id": "lc_b"}]}}]
    assert exercise.key_differences(first, second) == [
        ("[0].kwargs.usage_metadata.total_cost", None, 0),
        ("[1].kwargs.content[0].id", "lc_a", "lc_b"),
    ]
    assert exercise.key_differences(first, first) == []
