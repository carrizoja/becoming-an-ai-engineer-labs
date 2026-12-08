"""Import Module 2's RAG package, Module 4's agent code, and Module 5's course server without copying them.

Module 4's scripts import each other by bare name (`spike`, `bootstrap`). A Module 6 script
runs from its own folder, so those names would resolve to Module 6 files. `load_module4`
loads Module 4's files by path and registers them under the names they expect.

Module 5's `course_server` runs `import bootstrap` only to put Module 2 on the path. Once this
module is imported, that name already refers to it, and it does the same.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

MODULE_6 = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_6.parent
MODULE_2 = REPOSITORY_ROOT / "module-02-rag-vector-databases"
MODULE_4 = REPOSITORY_ROOT / "module-04-ai-agents"
MODULE_5 = REPOSITORY_ROOT / "module-05-mcp"
COURSE_SERVER = MODULE_5 / "course_server.py"

for folder in (MODULE_2, MODULE_5):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_module2_evaluation() -> ModuleType:
    """Load Module 2's faithfulness assessor. Module 4's spike imports it from `bootstrap`."""
    return _load("module2_evaluation", MODULE_2 / "06-evaluating-rag" / "evaluate_rag.py")


def load_module4() -> tuple[ModuleType, ModuleType]:
    """Return Module 4's spike helpers (`OLLAMA_URL`, `SYSTEM_PROMPT`, `MAX_STEPS`, `Run`) and its
    LangGraph exercise. Same interface as Module 5's bootstrap, so Module 5's code runs here too."""
    spike = _load("spike", MODULE_4 / "spike.py")
    langgraph_exercise = _load("module4_langgraph", MODULE_4 / "03-agents-with-langgraph" / "agents_with_langgraph.py")
    return spike, langgraph_exercise


def load_course_server() -> ModuleType:
    """Return Module 5's course server module (`create_server`, `chroma_search`, `format_results`)."""
    import course_server

    return course_server
