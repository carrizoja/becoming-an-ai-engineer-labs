"""Import Module 2's RAG package and Module 4's agent code without copying them.

Module 4's scripts import each other by bare name (`spike`, `bootstrap`). A Module 5 script
runs from its own folder, so those names would resolve to Module 5 files. `load_module4`
loads Module 4's files by path and registers them under the names they expect.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

MODULE_5 = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_5.parent
MODULE_2 = REPOSITORY_ROOT / "module-02-rag-vector-databases"
MODULE_4 = REPOSITORY_ROOT / "module-04-ai-agents"

if str(MODULE_2) not in sys.path:
    sys.path.insert(0, str(MODULE_2))


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_module2_evaluation() -> ModuleType:
    """Load Module 2's faithfulness assessor from its exercise script."""
    return _load("module2_evaluation", MODULE_2 / "06-evaluating-rag" / "evaluate_rag.py")


def load_module4() -> tuple[ModuleType, ModuleType]:
    """Return Module 4's spike helpers and its LangGraph exercise."""
    spike = _load("spike", MODULE_4 / "spike.py")
    langgraph_exercise = _load("module4_langgraph", MODULE_4 / "03-agents-with-langgraph" / "agents_with_langgraph.py")
    return spike, langgraph_exercise
