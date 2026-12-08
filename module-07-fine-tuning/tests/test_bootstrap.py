"""The bootstrap finds Module 2's `rag` and evaluation, and Module 6's regression gate."""

import sys
from pathlib import Path

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

import bootstrap  # noqa: E402


def test_imports_module_2_rag():
    from rag.data import load_corpus, load_questions
    from rag.pipeline import build_messages

    assert len(load_questions()) == 19
    assert len(load_corpus()) == 79
    assert callable(build_messages)


def test_loads_module_2_evaluation():
    evaluation = bootstrap.load_module2_evaluation()
    assert callable(evaluation.assess)


def test_loads_module_6_gate_without_replacing_this_bootstrap():
    gate = bootstrap.load_gate()

    assert callable(gate.score) and callable(gate.compare) and callable(gate.gate)
    # The gate runs `import bootstrap` for Module 6's bootstrap; it must get that one ...
    assert Path(gate.bootstrap.__file__).resolve() == bootstrap.MODULE_6 / "bootstrap.py"
    # ... while Module 7's scripts keep getting this one.
    assert sys.modules["bootstrap"] is bootstrap


def test_gate_checks_module_6_recorded_outputs():
    gate = bootstrap.load_gate()
    outputs = gate.load_outputs(gate.RECORDED_PATH)
    baseline = gate.json.loads(gate.BASELINE_PATH.read_text())

    assert gate.gate(outputs, baseline) == 0
