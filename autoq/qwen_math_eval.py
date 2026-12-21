from __future__ import annotations

import importlib
import sys
from pathlib import Path

from .paths import REPO_ROOT


EXTERNAL_QWEN_EVAL_DIR = REPO_ROOT / "Qwen2.5-Math-main" / "evaluation"
EXTERNAL_QWEN_LATEX2SYMPY_DIR = EXTERNAL_QWEN_EVAL_DIR / "latex2sympy"

_parser_module = None
_grader_module = None
_evaluate_module = None


def _load_external_official_module(module_name: str):
    if not EXTERNAL_QWEN_EVAL_DIR.exists():
        raise ImportError(
            "Official Qwen evaluation repo not found. Expected external official repo under "
            f"{EXTERNAL_QWEN_EVAL_DIR}"
        )

    eval_dir_str = str(EXTERNAL_QWEN_EVAL_DIR)
    latex_dir_str = str(EXTERNAL_QWEN_LATEX2SYMPY_DIR)
    if eval_dir_str not in sys.path:
        sys.path.insert(0, eval_dir_str)
    if latex_dir_str not in sys.path:
        sys.path.insert(0, latex_dir_str)

    loaded = sys.modules.get(module_name)
    loaded_file = Path(getattr(loaded, "__file__", "")).resolve() if loaded else None
    if loaded_file and EXTERNAL_QWEN_EVAL_DIR.resolve() not in loaded_file.parents:
        sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


def _load_official_modules():
    global _parser_module, _grader_module
    if _parser_module is None:
        _parser_module = _load_external_official_module("parser")
    if _grader_module is None:
        _grader_module = _load_external_official_module("grader")
    return _parser_module, _grader_module


def _load_official_evaluate_module():
    global _evaluate_module
    if _evaluate_module is None:
        _evaluate_module = _load_external_official_module("evaluate")
    return _evaluate_module


def qwen_data_name(dataset_type: str | None) -> str:
    name = (dataset_type or "").lower()
    if name == "gsm8k":
        return "gsm8k"
    if name == "mmlu_stem":
        return "mmlu_stem"
    if name in {"olympiadbench", "college_math", "minerva_math", "cmath", "cn_middle_school"}:
        return name
    if name in {"aime", "aimo_aime", "aime2025"}:
        return "aime24"
    if name in {"amc", "aimo_amc"}:
        return "amc23"
    return "math"


def official_extract_answer(text: str, dataset_type: str | None, *, use_last_number: bool = True) -> str:
    parser, _ = _load_official_modules()
    return parser.extract_answer(text or "", qwen_data_name(dataset_type), use_last_number=use_last_number)


def official_parse_ground_truth(example: dict, dataset_type: str | None) -> str:
    parser, _ = _load_official_modules()
    _, answer = parser.parse_ground_truth(example, qwen_data_name(dataset_type))
    return str(answer or "").strip()


def official_math_equal(
    predicted: str,
    reference: str,
    *,
    timeout: bool = False,
    timeout_seconds: float | None = None,
) -> bool:
    _, grader = _load_official_modules()
    return bool(grader.math_equal(predicted, reference, timeout=timeout))


def official_available() -> bool:
    try:
        _load_official_modules()
    except Exception:
        return False
    return True


def official_evaluate_predictions(
    samples: list[dict],
    dataset_type: str | None,
    *,
    prompt_type: str = "qwen25-math-cot",
) -> tuple[list[dict], dict]:
    evaluate_module = _load_official_evaluate_module()
    return evaluate_module.evaluate(
        data_name=qwen_data_name(dataset_type),
        prompt_type=prompt_type,
        samples=samples,
        execute=False,
    )
