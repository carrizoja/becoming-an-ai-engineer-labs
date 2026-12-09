"""Import Module 2's RAG package and evaluation, and Module 6's regression gate, without copying them.

Module 6's gate runs `import bootstrap` to reach Module 6's own bootstrap. A Module 7 script has
already imported this file under that name, so `load_gate` puts Module 6's bootstrap under the
name while the gate loads, then puts this one back.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

MODULE_7 = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_7.parent
MODULE_2 = REPOSITORY_ROOT / "module-02-rag-vector-databases"
MODULE_6 = REPOSITORY_ROOT / "module-06-llmops"
GATE = MODULE_6 / "04-regression-gate" / "regression_gate.py"

if str(MODULE_2) not in sys.path:
    sys.path.append(str(MODULE_2))


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_module2_evaluation() -> ModuleType:
    """Return Module 2's evaluation exercise (`assess`: refusal, citations, and faithfulness)."""
    return _load("module2_evaluation", MODULE_2 / "06-evaluating-rag" / "evaluate_rag.py")


def load_gate() -> ModuleType:
    """Return Module 6's regression gate (`Output`, `score`, `compare`, `gate`, `load_outputs`)."""
    this = sys.modules.get("bootstrap")
    path_before = list(sys.path)
    module6_bootstrap = _load("module6_bootstrap", MODULE_6 / "bootstrap.py")
    sys.modules["bootstrap"] = module6_bootstrap
    try:
        return _load("module6_regression_gate", GATE)
    finally:
        if this is not None:
            sys.modules["bootstrap"] = this
        else:
            del sys.modules["bootstrap"]
        # The gate puts Module 6's folder first on the path; Module 7's own names come first again.
        sys.path[:] = path_before + [p for p in sys.path if p not in path_before and p != str(MODULE_6)]
