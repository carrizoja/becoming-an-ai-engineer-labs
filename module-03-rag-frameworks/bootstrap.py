"""Import Module 2's shared RAG package without copying it."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

MODULE_3 = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_3.parent
MODULE_2 = REPOSITORY_ROOT / "module-02-rag-vector-databases"

if str(MODULE_2) not in sys.path:
    sys.path.insert(0, str(MODULE_2))


def _load_module2_script(folder: str, filename: str, name: str) -> ModuleType:
    """Load a script from one of Module 2's exercise folders, which are not importable packages."""
    path = MODULE_2 / folder / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Module 2 code from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_module2_chunking() -> ModuleType:
    """Load Module 2's section reconstruction code for default-splitter comparisons."""
    return _load_module2_script("02-chunking-strategies", "chunking.py", "module2_chunking")


def load_module2_evaluation() -> ModuleType:
    """Load Module 2's faithfulness judge (`assess`, `judge`, `JUDGE_MODEL`) from its evaluation exercise."""
    return _load_module2_script("06-evaluating-rag", "evaluate_rag.py", "module2_evaluation")
