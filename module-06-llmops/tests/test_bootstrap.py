"""The bootstrap finds Module 2's `rag`, Module 4's agent code, and Module 5's course server."""

import sys
from pathlib import Path

MODULE_6 = Path(__file__).resolve().parents[1]
if str(MODULE_6) not in sys.path:
    sys.path.insert(0, str(MODULE_6))

import bootstrap  # noqa: E402


def test_imports_module_2_rag():
    from rag.data import load_corpus, load_questions

    assert len(load_questions()) == 19
    assert load_corpus()


def test_loads_module_4_agent_settings():
    module4, langgraph_exercise = bootstrap.load_module4()
    assert module4.SYSTEM_PROMPT
    assert module4.MAX_STEPS > 0
    assert callable(langgraph_exercise.search_tool)  # what Module 5's client code uses


def test_loads_module_5_course_server_and_keeps_this_bootstrap():
    course_server = bootstrap.load_course_server()
    assert Path(course_server.__file__).resolve() == bootstrap.COURSE_SERVER
    assert sys.modules["bootstrap"] is bootstrap
    assert course_server.HOST == "127.0.0.1"
