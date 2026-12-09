"""Exercise 03's helpers: the training examples, the loss curves, the best checkpoint, and the chart."""

import importlib.util
import sys
from pathlib import Path

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

spec = importlib.util.spec_from_file_location("lora", MODULE_7 / "03-lora" / "lora.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)


def test_example_is_the_prompt_and_the_answer_as_the_completion():
    # Exercise 02 stores the whole conversation; the answer must not also be in the prompt, or the
    # model learns to copy it (loss near 0 from the first steps).
    row = {"messages": [{"role": "user", "content": "Sources: ... Question: q"},
                        {"role": "assistant", "content": "A [1]."}],
           "answer": "A [1].", "text": "ignored", "chunk": "c"}
    assert exercise.to_example(row) == {
        "prompt": [{"role": "user", "content": "Sources: ... Question: q"}],
        "completion": [{"role": "assistant", "content": "A [1]."}],
    }


HISTORY = [
    {"loss": 2.0, "step": 10, "epoch": 0.25},
    {"eval_loss": 1.5, "step": 25, "epoch": 0.6},
    {"loss": 1.2, "step": 30, "epoch": 0.75},
    {"eval_loss": 1.1, "step": 50, "epoch": 1.2},
    {"loss": 0.6, "step": 60, "epoch": 1.5},
    {"eval_loss": 1.1, "step": 75, "epoch": 1.8},
    {"eval_loss": 1.3, "step": 100, "epoch": 2.4},
    {"train_runtime": 99.0, "step": 100},
]


def test_curves_split_training_and_validation_loss():
    train, validation = exercise.curves(HISTORY)
    assert train == [(10, 2.0), (30, 1.2), (60, 0.6)]
    assert validation == [(25, 1.5), (50, 1.1), (75, 1.1), (100, 1.3)]


def test_best_point_is_the_lowest_validation_loss_and_the_earliest_on_a_tie():
    _, validation = exercise.curves(HISTORY)
    assert exercise.best_point(validation) == (50, 1.1)


def test_overfitting_is_reported_when_validation_loss_rises_after_its_best():
    _, validation = exercise.curves(HISTORY)
    report = exercise.overfitting(validation)
    assert report == {"best_step": 50, "best_loss": 1.1, "final_step": 100, "final_loss": 1.3,
                      "rise": 0.2, "overfit": True}


def test_no_overfitting_when_the_last_point_is_the_best():
    assert exercise.overfitting([(10, 2.0), (20, 1.0)])["overfit"] is False


def test_loss_chart_draws_both_curves_and_marks_the_best_step():
    train, validation = exercise.curves(HISTORY)
    svg = exercise.loss_svg(train, validation, best_step=50)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert svg.count("<polyline") == 2
    assert "training loss" in svg and "validation loss" in svg
    assert 'data-best-step="50"' in svg


class _FakeModel:
    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "adapter_model.safetensors").write_bytes(b"weights")
        (Path(folder) / "README.md").write_text("# Model Card for Model ID\n")


def test_saved_adapter_keeps_the_weights_without_peft_s_empty_model_card(tmp_path):
    exercise.save_adapter(_FakeModel(), tmp_path / "adapter")
    assert sorted(p.name for p in (tmp_path / "adapter").iterdir()) == ["adapter_model.safetensors"]
