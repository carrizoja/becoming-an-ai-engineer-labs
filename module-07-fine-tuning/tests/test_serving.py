"""Exercise 05's helpers: the Modelfiles, finding llama.cpp, the measurements, and the cleanup."""

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_7 = Path(__file__).resolve().parents[1]
if str(MODULE_7) not in sys.path:
    sys.path.insert(0, str(MODULE_7))

spec = importlib.util.spec_from_file_location("serving", MODULE_7 / "05-serving" / "serving.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)

TEMPLATE = '{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>{{ end }}'
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def test_modelfile_for_the_merged_model_sets_qwens_template_and_system_line():
    text = exercise.modelfile("/work/model-q4_k_m.gguf", TEMPLATE, SYSTEM)
    assert text.splitlines()[0] == "FROM /work/model-q4_k_m.gguf"
    assert f'TEMPLATE """{TEMPLATE}"""' in text
    assert f'SYSTEM """{SYSTEM}"""' in text
    assert "ADAPTER" not in text


def test_modelfile_for_the_adapter_route_builds_on_the_ollama_base_model():
    text = exercise.modelfile("qwen2.5:1.5b", TEMPLATE, SYSTEM, adapter="/work/adapter-f16.gguf")
    assert text.splitlines()[0] == "FROM qwen2.5:1.5b"
    assert "ADAPTER /work/adapter-f16.gguf" in text


def _tool(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def test_finds_the_llama_cpp_tools_in_the_release_and_source_folders(tmp_path):
    quantize = _tool(tmp_path / "bin" / "llama-b13075" / "llama-quantize")
    convert = _tool(tmp_path / "src" / "llama.cpp-b13075" / "convert_hf_to_gguf.py")
    lora = _tool(tmp_path / "src" / "llama.cpp-b13075" / "convert_lora_to_gguf.py")
    assert exercise.find_tools(tmp_path) == {"quantize": quantize, "convert": convert, "convert_lora": lora}


def test_missing_llama_cpp_tools_are_named(tmp_path):
    _tool(tmp_path / "src" / "convert_hf_to_gguf.py")
    with pytest.raises(FileNotFoundError) as error:
        exercise.find_tools(tmp_path)
    assert "llama-quantize" in str(error.value) and "convert_lora_to_gguf.py" in str(error.value)
    assert "b13075" in str(error.value)


def test_memory_of_a_loaded_model_comes_from_ollamas_process_list():
    processes = {"models": [{"name": "llama3.1:8b", "size": 5_500_000_000, "size_vram": 5_500_000_000},
                            {"name": "module7-qwen:latest", "size": 1_600_000_000, "size_vram": 1_200_000_000}]}
    assert exercise.memory_gb(processes, "module7-qwen") == {"size_gb": 1.6, "vram_gb": 1.2}
    assert exercise.memory_gb(processes, "missing") is None


def test_remove_intermediate_files_deletes_the_work_folder_and_reports_its_size(tmp_path):
    work = tmp_path / "work"
    (work / "merged").mkdir(parents=True)
    (work / "merged" / "model.safetensors").write_bytes(b"x" * 2_000_000)
    (work / "model-f16.gguf").write_bytes(b"x" * 1_000_000)
    assert exercise.remove_intermediate_files(work) == 0.003
    assert not work.exists()


def test_modelfile_caps_the_answer_length_like_exercise_04():
    text = exercise.modelfile("/work/model.gguf", TEMPLATE, SYSTEM, num_predict=200)
    assert "PARAMETER num_predict 200" in text


@pytest.mark.parametrize(
    ("answer", "repeats"),
    [("It runs [1]. It stops [2]. It is done [1].", False),
     ("The model returns a request [3]. The model returns a request [3]. The model returns a request [3]. The", True)],
)
def test_repeating_answers_are_detected(answer, repeats):
    assert exercise.repeats_itself(answer) is repeats


def test_latency_summary_reports_median_and_p95_as_well_as_the_mean():
    summary = exercise.latency([0.5, 0.6, 0.7, 0.8, 300.0])
    assert summary == {"mean": 60.52, "median": 0.7, "p95": 300.0}


def test_each_quantization_gets_its_own_ollama_model_and_file():
    assert exercise.QUANTIZATIONS == ("Q4_K_M", "Q8_0")
    assert exercise.merged_model_name("Q4_K_M") == "module7-qwen-cited-q4_k_m"
    assert exercise.merged_model_name("Q8_0") == "module7-qwen-cited-q8_0"
    assert exercise.gguf_name("Q8_0") == "model-q8_0.gguf"
