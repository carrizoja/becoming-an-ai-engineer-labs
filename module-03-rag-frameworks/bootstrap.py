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


def load_module2_chunking() -> ModuleType:
    """Load Module 2's section reconstruction code for default-splitter comparisons."""
    path = MODULE_2 / "02-chunking-strategies" / "chunking.py"
    spec = importlib.util.spec_from_file_location("module2_chunking", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Module 2 chunking code from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
