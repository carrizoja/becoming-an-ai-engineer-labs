"""Scoring shared by exercises 01 and 04: format checks, per-question rows, and the summary."""

import sys
from pathlib import Path

import pytest

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import evaluation  # noqa: E402
from rag.data import Question  # noqa: E402


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("A token is a piece of text [1]. Models read tokens [2].",
         {"refusal_only": False, "mixed_refusal": False, "cites": True, "starts_with_citation": False,
          "at_most_3_sentences": True}),
        ("NOT_IN_SOURCES", {"refusal_only": True, "mixed_refusal": False, "cites": False,
                            "starts_with_citation": False, "at_most_3_sentences": True}),
        ("[1] Tokens are pieces. NOT_IN_SOURCES", {"refusal_only": False, "mixed_refusal": True, "cites": True,
                                                  "starts_with_citation": True, "at_most_3_sentences": True}),
        ("One [1]. Two [1]. Three [2]. Four [3].", {"refusal_only": False, "mixed_refusal": False, "cites": True,
                                                    "starts_with_citation": False, "at_most_3_sentences": False}),
    ],
)
def test_format_checks(answer, expected):
    assert evaluation.format_checks(answer) == expected


ANSWERABLE = Question("What is a token?", ("lesson-a#0",))
UNANSWERABLE = Question("Who won the 1998 World Cup?", ())


def test_evaluate_records_each_answer_with_its_verdict_and_time():
    answers = iter(["A token is text [1].", "NOT_IN_SOURCES"])
    verdicts = {"A token is text [1].": ("faithful", ""), "NOT_IN_SOURCES": ("correct refusal", "")}
    rows = evaluation.evaluate(
        lambda question, chunks: next(answers),
        [ANSWERABLE, UNANSWERABLE], [["chunk"], ["chunk"]],
        assess=lambda question, answer, hits: verdicts[answer],
    )

    assert [r["verdict"] for r in rows] == ["faithful", "correct refusal"]
    assert [r["answerable"] for r in rows] == [True, False]
    assert rows[0]["cites"] and rows[1]["refusal_only"]
    assert all(r["seconds"] >= 0 for r in rows)


def _row(verdict, answerable=True, seconds=1.0, **checks):
    base = {"refusal_only": False, "mixed_refusal": False, "cites": True, "starts_with_citation": False,
            "at_most_3_sentences": True}
    return {"verdict": verdict, "answerable": answerable, "seconds": seconds, **base, **checks}


def test_summary_counts_faithfulness_citations_refusals_and_time():
    rows = [
        _row("faithful", seconds=1.0),
        _row("faithful", seconds=2.0, starts_with_citation=True),
        _row("unfaithful", seconds=3.0, at_most_3_sentences=False),
        # A refusal mixed into a cited answer: `assess` calls it refused, so it is not a cited answer.
        _row("refused", seconds=0.5, mixed_refusal=True),
        _row("uncited", seconds=1.5, cites=False),
        _row("faithful", seconds=1.0),
        _row("correct refusal", answerable=False, seconds=0.5, cites=False, refusal_only=True),
    ]
    summary = evaluation.summarize(rows)

    assert summary["faithful"] == "3/4"
    assert summary["faithful_rate"] == 0.75
    assert summary["cited_answers"] == "4/6"
    assert summary["wrong_refusals"] == 1
    assert summary["mixed_refusals"] == 1
    assert summary["correct_refusals"] == "1/1"
    assert summary["starts_with_citation"] == 1
    assert summary["within_three_sentences"] == "6/7"
    assert summary["seconds_per_question"] == 1.36
    assert summary["verdicts"] == {"faithful": 3, "unfaithful": 1, "refused": 1, "uncited": 1, "correct refusal": 1}


def test_score_answers_scores_recorded_answers_and_keeps_their_times():
    rows = evaluation.score_answers(
        [("A token is text [1].", 2.5), ("NOT_IN_SOURCES", 0.4)],
        [ANSWERABLE, UNANSWERABLE], [["chunk"], ["chunk"]],
        assess=lambda question, answer, hits: ("faithful", "") if "[1]" in answer else ("correct refusal", ""),
    )
    assert [(r["verdict"], r["seconds"]) for r in rows] == [("faithful", 2.5), ("correct refusal", 0.4)]
    assert rows[0]["question"] == "What is a token?" and rows[0]["answerable"] is True


def test_format_rate_counts_answers_in_the_trained_format():
    good = {"refusal_only": False, "mixed_refusal": False, "cites": True, "starts_with_citation": False,
            "at_most_3_sentences": True}
    rows = [
        good,
        {**good, "starts_with_citation": True},
        {**good, "at_most_3_sentences": False},
        {**good, "mixed_refusal": True},
        {**good, "cites": False},
        {**good, "refusal_only": True, "cites": False},
    ]
    assert evaluation.format_rate(rows) == round(2 / 6, 4)
