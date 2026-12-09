"""Exercise 04's gate and side-by-side helpers. None of these needs a model."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

from rag.data import Chunk, load_questions  # noqa: E402

spec = importlib.util.spec_from_file_location("evaluating", MODULE_7 / "04-evaluating" / "evaluating.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)

QUESTIONS = load_questions()


def _chunk(chunk_id):
    return Chunk(chunk_id, "lesson", "Lesson", "Heading", "text")


def _row(question, verdict, **checks):
    base = {"refusal_only": False, "mixed_refusal": False, "cites": True, "starts_with_citation": False,
            "at_most_3_sentences": True}
    return {"question": question.question, "answerable": question.answerable, "answer": "A [1].",
            "seconds": 1.0, "verdict": verdict, "detail": "", **base, **checks}


def test_rows_become_module_6_outputs_with_the_retrieved_ids():
    rows = [_row(QUESTIONS[0], "faithful")]
    outputs = exercise.to_outputs(rows, [[_chunk("a"), _chunk("b")]])
    assert outputs[0].retrieved_ids == ["a", "b"]
    assert outputs[0].attempted_calls == 1  # the pipeline always retrieves
    assert outputs[0].verdict == "faithful" and outputs[0].error is None


def test_scores_are_module_6_metrics_plus_the_format_rate():
    rows = [_row(q, "faithful" if q.answerable else "correct refusal") for q in QUESTIONS]
    scores = exercise.scores(rows, [[_chunk("x")] for _ in QUESTIONS])
    assert set(scores) == {"recall_at_5", "hit_rate_at_5", "tool_call_rate", "cited_answer_rate",
                           "faithfulness_rate", "completed_rate", "format_rate"}
    assert scores["format_rate"] == 1.0 and scores["faithfulness_rate"] == 1.0


def _write(path, rows, hits):
    path.write_text(json.dumps({"rows": rows, "retrieved_ids": [[c.id for c in h] for h in hits]}))


def test_check_passes_at_the_baseline_and_fails_below_it(tmp_path, capsys):
    hits = [[_chunk("x")] for _ in QUESTIONS]
    good = [_row(q, "faithful" if q.answerable else "correct refusal") for q in QUESTIONS]
    worse = [_row(q, "refused", mixed_refusal=True) if q.answerable else _row(q, "correct refusal")
             for q in QUESTIONS]
    baseline = exercise.make_baseline(exercise.scores(good, hits), "adapter")
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    _write(tmp_path / "good.json", good, hits)
    _write(tmp_path / "worse.json", worse, hits)

    assert exercise.check(tmp_path / "good.json", tmp_path / "baseline.json") == 0
    assert "Gate passed" in capsys.readouterr().out
    assert exercise.check(tmp_path / "worse.json", tmp_path / "baseline.json") == 1
    out = capsys.readouterr().out
    assert "Gate FAILED" in out and "cited_answer_rate" in out and "format_rate" in out


@pytest.mark.parametrize(
    ("first", "swapped", "winner"),
    [("B", "A", "adapter"), ("A", "B", "base"), ("A", "A", "tie"), ("tie", "B", "tie"), ("B", "B", "tie")],
)
def test_side_by_side_counts_a_win_only_when_both_orders_agree(first, swapped, winner):
    # First order: A is the base model, B the adapter. Swapped: A is the adapter, B the base model.
    assert exercise.side_by_side_winner(first, swapped) == {"adapter": "adapter", "base": "base",
                                                             "tie": "tie"}[winner]


@pytest.mark.parametrize(
    ("answer", "leaks"),
    [("Paris is the capital of France.", False), ("Paris is the capital [1].", True),
     ("NOT_IN_SOURCES", True), ("Use list[0] to get the first item.", False)],
)
def test_task_format_leaking_into_general_answers(answer, leaks):
    assert exercise.leaks_task_format(answer) is leaks


def test_committed_outputs_pass_for_the_adapter_and_fail_for_the_base_model(capsys):
    here = MODULE_7 / "04-evaluating"
    assert exercise.check(here / "outputs-adapter.json") == 0
    assert exercise.check(here / "outputs-base.json") == 1
    assert "cited_answer_rate" in capsys.readouterr().out
