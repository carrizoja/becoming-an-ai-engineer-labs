"""Exercise 02's training-set steps, with fixed vectors and a fake teacher: no Ollama, no network."""

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import bootstrap  # noqa: E402,F401
from rag.data import Chunk, Question  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "training_set", MODULE_7 / "02-training-set" / "training_set.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)

VECTORS = {
    "What is a token?": [1.0, 0.0, 0.0],
    "Explain what a token is": [0.95, 0.31, 0.0],  # cosine 0.95 to the evaluation question
    "How are tokens priced?": [0.7, 0.714, 0.0],  # cosine 0.70: inside the review band
    "What is a vector database?": [0.0, 0.0, 1.0],
    "How do I fine-tune a model?": [0.0, 1.0, 0.0],
}


def fake_embed(texts):
    return [VECTORS[t] for t in texts]


def pair(chunk, question, kind="answerable"):
    return {"chunk": chunk, "kind": kind, "question": question, "answer": "Tokens are pieces [1]."}


def test_planted_copy_of_an_evaluation_question_is_dropped():
    evaluation_questions = [Question("What is a token?", ("a",))]
    planted = pair("c1", "What is a token?")
    paraphrase = pair("c2", "Explain what a token is")
    unrelated = pair("c3", "What is a vector database?")

    kept, dropped, review = exercise.contamination_check(
        [planted, paraphrase, unrelated], evaluation_questions, fake_embed)

    assert kept == [unrelated]
    assert dropped == [planted, paraphrase]
    assert review == []


def test_contamination_threshold_and_review_band():
    evaluation_questions = [Question("What is a token?", ("a",))]
    in_band = pair("c1", "How are tokens priced?")
    far = pair("c2", "What is a vector database?")

    kept, dropped, review = exercise.contamination_check(
        [in_band, far], evaluation_questions, fake_embed, threshold=0.75, band_low=0.65)

    assert kept == [in_band, far]  # below 0.75 is kept, but a person reviews it
    assert dropped == []
    assert [(r["question"], r["evaluation_question"]) for r in review] == [
        ("How are tokens priced?", "What is a token?")]
    assert 0.65 <= review[0]["similarity"] < 0.75


def test_chunks_that_source_an_evaluation_question_are_excluded():
    chunks = [Chunk(f"c{i}", "l", "L", "H", "t") for i in range(4)]
    questions = [Question("q1", ("c1",)), Question("q2", ("c1", "c3")), Question("q3", ())]

    usable, excluded = exercise.usable_chunks(chunks, questions)

    assert [c.id for c in usable] == ["c0", "c2"]
    assert [c.id for c in excluded] == ["c1", "c3"]


def test_deduplicate_ignores_case_and_punctuation_and_keeps_the_first():
    pairs = [pair("c1", "What is a token?"), pair("c2", "what is a  token"), pair("c2", "Why tokens?")]

    unique = exercise.deduplicate(pairs)

    assert [p["question"] for p in unique] == ["What is a token?", "Why tokens?"]


def test_split_puts_no_chunk_in_both_sets():
    pairs = [pair(f"c{i % 10}", f"question {i}") for i in range(40)]

    train, validation = exercise.split_by_chunk(pairs, validation_fraction=0.1, seed=7)

    assert {p["chunk"] for p in train}.isdisjoint({p["chunk"] for p in validation})
    assert len(train) + len(validation) == len(pairs)
    assert len({p["chunk"] for p in validation}) == 1
    assert (train, validation) == exercise.split_by_chunk(pairs, validation_fraction=0.1, seed=7)


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("A token is a piece of text [1].", True),
        ("NOT_IN_SOURCES", False),
        ("A token is a piece of text.", False),
        ("[1] A token is a piece of text.", False),
        ("A token is a piece of text [5].", False),
        ("One [1]. Two [1]. Three [2]. Four [3].", False),
    ],
)
def test_answer_quality_filter(answer, ok):
    assert (exercise.answer_problem(answer, sources=4) is None) is ok


def test_chat_template_turns_messages_into_text():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize):
            assert tokenize is False
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    rows = exercise.apply_chat_template(
        [{**pair("c1", "q"), "prompt": "P"}], Tokenizer())

    assert rows[0]["text"] == "user:P|assistant:Tokens are pieces [1]."
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": "Tokens are pieces [1]."}
