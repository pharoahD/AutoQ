import json
import random
import re
import signal
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .paths import (
    AIME_CSV_DATA_PATH,
    AIME_2025_DATA_PATH,
    AIMO_AIME_DATA_PATH,
    AIMO_AMC_DATA_PATH,
    COLLEGE_MATH_DATA_PATH,
    CMATH_DATA_PATH,
    CN_MIDDLE_SCHOOL_DATA_PATH,
    DEEPSCALER_DATA_PATH,
    GSM8K_DATA_DIR,
    MATH_DATA_DIR,
    MINERVA_MATH_DATA_PATH,
    MMLU_STEM_DATA_PATH,
    OLYMPIADBENCH_DATA_PATH,
    OMNI_MATH_DATA_PATH,
)

try:  # pragma: no cover - official Qwen eval dependencies are optional locally
    from .qwen_math_eval import official_extract_answer, official_math_equal, official_parse_ground_truth
except Exception:  # pragma: no cover
    official_extract_answer = None
    official_math_equal = None
    official_parse_ground_truth = None


try:  # pragma: no cover - optional dependency
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
except ImportError:  # pragma: no cover - optional dependency
    sp = None
    parse_expr = None
    standard_transformations = ()
    implicit_multiplication_application = None

try:  # pragma: no cover - optional dependency
    import pandas as pd
except ImportError:  # pragma: no cover - optional dependency
    pd = None


HASH_ANS_RE = re.compile(r"####\s*(.+)")
INVALID_ANS = "[invalid]"
LATEX_WRAPPERS = ("boxed", "text", "textbf", "mathrm", "operatorname")
OMNI_MATH_DEFAULT_DOMAINS = ("Algebra", "Number Theory", "Combinatorics", "Geometry")
CHOICE_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOCAL_SYMPY_MATCH_TIMEOUT_SECONDS = 1.0


class _LocalSympyTimeout(Exception):
    pass


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_json(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return payload


def write_jsonl(path: Path, records: Iterable[Dict], append: bool = False) -> None:
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _strip_outer_math_delimiters(text: str) -> str:
    stripped = text.strip()
    pairs = [
        ("\\(", "\\)"),
        ("\\[", "\\]"),
        ("$", "$"),
    ]
    changed = True
    while changed:
        changed = False
        for start, end in pairs:
            if stripped.startswith(start) and stripped.endswith(end) and len(stripped) > len(start) + len(end):
                stripped = stripped[len(start) : -len(end)].strip()
                changed = True
    return stripped


def _extract_braced(text: str, open_index: int) -> tuple[str, int] | None:
    if open_index >= len(text) or text[open_index] != "{":
        return None

    depth = 0
    collected: List[str] = []
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
            if depth > 1:
                collected.append(char)
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(collected), index + 1
            collected.append(char)
        else:
            collected.append(char)
    return None


def _unwrap_latex_wrapper(text: str) -> str:
    stripped = text.strip()
    for wrapper in LATEX_WRAPPERS:
        prefix = f"\\{wrapper}" + "{"
        if stripped.startswith(prefix):
            extracted = _extract_braced(stripped, len(prefix) - 1)
            if extracted and extracted[1] == len(stripped):
                return extracted[0].strip()
    return stripped


def _extract_last_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    start = text.rfind(marker)
    while start != -1:
        extracted = _extract_braced(text, start + len(marker) - 1)
        if extracted:
            return extracted[0].strip()
        start = text.rfind(marker, 0, start)
    return None


def _strip_leading_choice_marker(text: str) -> str:
    stripped = text.strip()
    patterns = [
        re.compile(r"^\(([A-Z])\)\s+"),
        re.compile(r"^([A-Z])\.\s+"),
        re.compile(r"^([A-Z])\s+"),
    ]
    for pattern in patterns:
        match = pattern.match(stripped)
        if match:
            return stripped[match.end() :].strip()
    return stripped


def _extract_leading_choice_label(text: str) -> str | None:
    stripped = text.strip()
    match = re.match(r"^\(?\s*([A-E])\s*\)?(?:[.)]|:)?(?:\s+|$)", stripped)
    return match.group(1) if match else None


def _extract_stated_choice_label(text: str) -> str | None:
    match = re.search(
        r"\b(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-E])\)?(?:[.)])?\b",
        text,
    )
    return match.group(1) if match else None


def normalize_final_answer(text: str) -> str:
    if not text:
        return INVALID_ANS

    normalized = str(text).strip()
    if not normalized or normalized == INVALID_ANS:
        return INVALID_ANS

    normalized = normalized.replace("\u2212", "-").replace("\uff0d", "-")
    normalized = normalized.replace("\\%", "%").replace("\n", " ")
    normalized = normalized.replace("\\left", "").replace("\\right", "")
    normalized = normalized.replace("`", "").strip()
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if "####" in normalized:
        normalized = normalized.split("####")[-1].strip()

    previous = None
    while previous != normalized:
        previous = normalized
        normalized = _strip_outer_math_delimiters(normalized)
        normalized = _unwrap_latex_wrapper(normalized)
        normalized = normalized.strip()

    normalized = re.sub(
        r"^(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\-]?\s*",
        "",
        normalized,
        flags=re.IGNORECASE,
    )
    stated_choice = _extract_stated_choice_label(normalized)
    if stated_choice:
        return stated_choice
    if re.fullmatch(r"\(?\s*[A-Ea-e]\s*\)?[.)]?", normalized):
        return re.search(r"[A-Ea-e]", normalized).group(0).upper()
    leading_choice = _extract_leading_choice_label(normalized)
    if leading_choice and leading_choice in "ABCDE" and len(normalized) > len(leading_choice):
        return leading_choice
    normalized = _strip_leading_choice_marker(normalized)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", normalized):
        normalized = normalized.replace(",", "")
    normalized = normalized.strip(" .銆?,")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized or INVALID_ANS


def _format_answer_scalar(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _uses_strict_qwen_math_evaluation(dataset_type: str | None) -> bool:
    return (dataset_type or "").strip().lower() == "math"


def extract_final_answer(text: str, dataset_type: str | None = None) -> str:
    if _uses_strict_qwen_math_evaluation(dataset_type):
        if official_extract_answer is None:
            raise RuntimeError("Qwen's official answer parser is required for dataset_type=math")
        try:
            return normalize_final_answer(official_extract_answer(text, "math"))
        except Exception:
            return INVALID_ANS

    if dataset_type and official_extract_answer is not None:
        try:
            extracted = official_extract_answer(text, dataset_type)
            return normalize_final_answer(extracted)
        except Exception:
            pass

    content = text or ""
    hash_matches = HASH_ANS_RE.findall(content)
    if hash_matches:
        return normalize_final_answer(hash_matches[-1])

    boxed = _extract_last_boxed(content)
    if boxed:
        return normalize_final_answer(boxed)

    return INVALID_ANS


def _replace_latex_frac(text: str) -> str:
    marker = "\\frac"
    while marker in text:
        start = text.find(marker)
        first_start = start + len(marker)
        if first_start >= len(text) or text[first_start] != "{":
            break
        first = _extract_braced(text, first_start)
        if not first:
            break
        second_start = first[1]
        if second_start >= len(text) or text[second_start] != "{":
            break
        second = _extract_braced(text, second_start)
        if not second:
            break
        replacement = f"(({first[0]})/({second[0]}))"
        text = text[:start] + replacement + text[second[1] :]
    return text


def _replace_latex_sqrt(text: str) -> str:
    marker = "\\sqrt"
    while marker in text:
        start = text.find(marker)
        cursor = start + len(marker)
        root_index = None
        if cursor < len(text) and text[cursor] == "[":
            closing = text.find("]", cursor + 1)
            if closing == -1:
                break
            root_index = text[cursor + 1 : closing].strip()
            cursor = closing + 1
        if cursor >= len(text) or text[cursor] != "{":
            break
        extracted = _extract_braced(text, cursor)
        if not extracted:
            break
        if root_index:
            replacement = f"(({extracted[0]})**(1/({root_index})))"
        else:
            replacement = f"sqrt({extracted[0]})"
        text = text[:start] + replacement + text[extracted[1] :]
    return text


def _latexish_to_sympy(text: str) -> str:
    converted = text
    converted = converted.replace("%", "")
    converted = converted.replace("\\cdot", "*").replace("\\times", "*")
    converted = converted.replace("\\pi", "pi")
    converted = _replace_latex_frac(converted)
    converted = _replace_latex_sqrt(converted)
    converted = converted.replace("^", "**")
    converted = converted.replace("{", "(").replace("}", ")")
    converted = re.sub(r"(?<![A-Za-z])i(?![A-Za-z])", "I", converted)
    converted = re.sub(r"(?<=\d)\s+(?=[A-Za-z(])", "*", converted)
    converted = converted.replace("\\", "")
    return converted


def _skip_sympy_matching(text: str) -> bool:
    stripped = text.strip()
    lowered = stripped.lower()

    # These answers are usually structured labels, ratios, or verbal forms.
    # Exact normalized-string comparison is safer than symbolic parsing.
    if any(marker in stripped for marker in ("\\ge", "\\le", ">=", "<=", "\\neq")):
        return True
    if re.fullmatch(r"[A-Z]", stripped):
        return True
    if re.fullmatch(r"\(?\s*[A-Z](?:\s*,\s*[A-Z])+\s*\)?", stripped):
        return True
    if ":" in stripped and re.search(r"\d", stripped):
        return True
    if re.search(r"\b(?:or|and|all|none)\b", lowered):
        return True
    return False


def _try_sympy_normalize(text: str):
    if sp is None or parse_expr is None:
        return None
    if _skip_sympy_matching(text):
        return None

    try:
        expr = parse_expr(
            _latexish_to_sympy(text),
            transformations=standard_transformations + (implicit_multiplication_application,),
            evaluate=True,
        )
    except Exception:
        return None

    try:
        if hasattr(sp, "Tuple") and isinstance(expr, sp.Tuple):
            return tuple(sp.simplify(item) for item in expr)
        if isinstance(expr, (list, tuple)):
            normalized_items = []
            for item in expr:
                normalized_item = sp.simplify(item)
                normalized_items.append(normalized_item)
            return tuple(normalized_items)
        if not isinstance(expr, sp.Basic):
            return None
        if getattr(expr, "is_Relational", False):
            return None
        return sp.simplify(expr)
    except Exception:
        return None


def _sympy_values_equal(predicted_expr, gold_expr) -> bool:
    if isinstance(predicted_expr, tuple) or isinstance(gold_expr, tuple):
        if not isinstance(predicted_expr, tuple) or not isinstance(gold_expr, tuple):
            return False
        if len(predicted_expr) != len(gold_expr):
            return False
        return all(_sympy_values_equal(pred_item, gold_item) for pred_item, gold_item in zip(predicted_expr, gold_expr))

    try:
        return sp.simplify(predicted_expr - gold_expr) == 0
    except Exception:
        return False


def _local_sympy_match(predicted_norm: str, gold_norm: str) -> bool:
    predicted_expr = _try_sympy_normalize(predicted_norm)
    gold_expr = _try_sympy_normalize(gold_norm)
    if predicted_expr is not None and gold_expr is not None:
        return _sympy_values_equal(predicted_expr, gold_expr)
    return False


def _local_sympy_match_with_timeout(predicted_norm: str, gold_norm: str) -> bool:
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        return _local_sympy_match(predicted_norm, gold_norm)

    def _raise_timeout(signum, frame):
        raise _LocalSympyTimeout()

    previous_handler = signal.getsignal(signal.SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, LOCAL_SYMPY_MATCH_TIMEOUT_SECONDS)
        return _local_sympy_match(predicted_norm, gold_norm)
    except _LocalSympyTimeout:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _compact_math_answer(text: str) -> str:
    compacted = normalize_final_answer(text)
    compacted = compacted.replace("\\left", "").replace("\\right", "")
    compacted = compacted.replace("\\,", "")
    compacted = re.sub(r"\s+", "", compacted)
    return compacted.lower()


def _normalize_latex_scientific_notation(text: str) -> str:
    normalized = _compact_math_answer(text)
    normalized = normalized.replace("\\cdot10", "\\times10")
    normalized = normalized.replace("×10", "\\times10")
    normalized = re.sub(
        r"(?P<mantissa>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\\times10\^\{?(?P<exp>[+-]?\d+)\}?",
        lambda match: f"{match.group('mantissa')}e{match.group('exp')}",
        normalized,
    )
    normalized = re.sub(
        r"(?<![a-z0-9.])10\^\{?(?P<exp>[+-]?\d+)\}?",
        lambda match: f"1e{match.group('exp')}",
        normalized,
    )
    return normalized


def _split_unordered_answer_items(text: str) -> list[str]:
    compacted = _compact_math_answer(text)
    compacted = compacted.replace("\\text{and}", ",").replace("and", ",")
    compacted = compacted.replace("，", ",")
    compacted = compacted.strip("()[]{}")
    if "," not in compacted:
        return []
    return [item for item in compacted.split(",") if item]


def _unordered_items_equal(predicted: str, gold: str) -> bool:
    predicted_items = _split_unordered_answer_items(predicted)
    gold_items = _split_unordered_answer_items(gold)
    return bool(predicted_items and len(predicted_items) == len(gold_items) and sorted(predicted_items) == sorted(gold_items))


def answers_match(predicted: str, gold: str, dataset_type: str | None = None) -> bool:
    if _uses_strict_qwen_math_evaluation(dataset_type):
        if official_math_equal is None:
            raise RuntimeError("Qwen's official math grader is required for dataset_type=math")
        try:
            return bool(official_math_equal(predicted, gold, timeout=True))
        except Exception:
            return False

    if dataset_type and official_math_equal is not None:
        try:
            if official_math_equal(predicted, gold, timeout=True):
                return True
        except Exception:
            pass

    predicted_norm = normalize_final_answer(predicted)
    gold_norm = normalize_final_answer(gold)

    if predicted_norm == INVALID_ANS or gold_norm == INVALID_ANS:
        return False

    if predicted_norm == gold_norm:
        return True

    if _compact_math_answer(predicted_norm) == _compact_math_answer(gold_norm):
        return True

    if _normalize_latex_scientific_notation(predicted_norm) == _normalize_latex_scientific_notation(gold_norm):
        return True

    if _unordered_items_equal(predicted_norm, gold_norm):
        return True

    if re.fullmatch(r"-?\d+", predicted_norm) and re.fullmatch(r"-?\d+", gold_norm):
        return int(predicted_norm) == int(gold_norm)

    if predicted_norm.replace(" ", "") == gold_norm.replace(" ", ""):
        return True

    if predicted_norm.endswith("%") and gold_norm.endswith("%"):
        return normalize_final_answer(predicted_norm[:-1]) == normalize_final_answer(gold_norm[:-1])

    if predicted_norm.startswith("(") and gold_norm.startswith("("):
        return predicted_norm.replace(" ", "") == gold_norm.replace(" ", "")

    return _local_sympy_match_with_timeout(predicted_norm, gold_norm)


def load_gsm8k_examples(
    split: str = "train",
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
) -> List[Dict]:
    path = Path(data_path) if data_path else GSM8K_DATA_DIR / f"{split}.jsonl"
    examples = read_jsonl(path)
    subset = examples[start_idx:] if limit is None else examples[start_idx : start_idx + limit]

    prepared = []
    for example_idx, example in enumerate(subset, start=start_idx):
        prepared.append(
            {
                "example_idx": example_idx,
                "question": example["question"].strip(),
                "answer": example["answer"].strip(),
                "gold_final_answer": extract_final_answer(example["answer"]),
                "dataset_type": "gsm8k",
            }
        )
    return prepared


def load_deepscaler_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else DEEPSCALER_DATA_PATH
    examples = read_json(path)
    if sample_method == "slice":
        selected_indices = list(range(start_idx, len(examples) if limit is None else min(start_idx + limit, len(examples))))
    elif sample_method == "random":
        selected_indices = list(range(len(examples)))
        random.Random(sample_seed).shuffle(selected_indices)
        selected_indices = selected_indices[start_idx:] if limit is None else selected_indices[start_idx : start_idx + limit]
    else:
        raise ValueError(f"Unsupported sample_method for deepscaler: {sample_method}")

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        gold_answer = normalize_final_answer(example.get("answer", ""))
        prepared.append(
            {
                "example_idx": example_idx,
                "question": example["problem"].strip(),
                "answer": (example.get("solution") or example.get("answer") or "").strip(),
                "gold_final_answer": gold_answer,
                "dataset_type": "deepscaler",
            }
        )
    return prepared


def load_math_examples(
    split: str = "train",
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else MATH_DATA_DIR / f"{split}.jsonl"
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        raw_answer = example.get("answer")
        answer_text = (
            normalize_final_answer(raw_answer)
            if raw_answer is not None
            else extract_final_answer(str(example.get("solution") or ""), dataset_type="math")
        )
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["problem"]).strip(),
                "answer": str(example.get("solution") or example.get("answer") or "").strip(),
                "gold_final_answer": answer_text,
                "dataset_type": "math",
                "subject": example.get("subject"),
                "level": example.get("level"),
                "source_id": example.get("unique_id"),
            }
        )
    return prepared


def load_college_math_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else COLLEGE_MATH_DATA_PATH
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        if official_parse_ground_truth is not None:
            try:
                answer_text = official_parse_ground_truth(example, "college_math") or INVALID_ANS
            except Exception:
                answer_text = normalize_final_answer(example.get("answer", ""))
        else:
            answer_text = normalize_final_answer(example.get("answer", ""))
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["question"]).strip(),
                "answer": str(example.get("answer") or "").strip(),
                "gold_final_answer": answer_text,
                "dataset_type": "college_math",
                "source_id": example.get("question_number"),
                "data_source": example.get("data_source"),
                "data_topic": example.get("data_topic"),
                "license": example.get("license"),
            }
        )
    return prepared


def load_minerva_math_examples(
    split: str = "test",
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = (
        Path(data_path)
        if data_path
        else MINERVA_MATH_DATA_PATH.with_name(f"{split}.jsonl")
    )
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        solution_text = str(example.get("solution") or "").strip()
        if official_parse_ground_truth is not None:
            try:
                answer_text = official_parse_ground_truth(example, "minerva_math") or INVALID_ANS
            except Exception:
                answer_text = extract_final_answer(solution_text, dataset_type="minerva_math")
        else:
            answer_text = extract_final_answer(solution_text, dataset_type="minerva_math")
        prepared.append(
            {
                "example_idx": int(example.get("idx", example_idx)),
                "question": str(example["problem"]).strip(),
                "answer": solution_text,
                "gold_final_answer": answer_text,
                "dataset_type": "minerva_math",
                "source_id": example.get("idx"),
                "type": example.get("type"),
            }
        )
    return prepared


def _format_multiple_choice_question(question: str, choices: List[str]) -> str:
    option_lines = [
        f"{CHOICE_LABELS[index]}. {str(choice).strip()}"
        for index, choice in enumerate(choices)
    ]
    return f"{str(question).strip()}\n\nChoices:\n" + "\n".join(option_lines)


def load_mmlu_stem_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else MMLU_STEM_DATA_PATH
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        choices = [str(choice).strip() for choice in example.get("choices", [])]
        answer_index = int(example.get("answer"))
        if answer_index < 0 or answer_index >= len(choices):
            raise ValueError(f"Invalid MMLU answer index {answer_index} for example {example_idx}")
        answer_label = CHOICE_LABELS[answer_index]
        prepared.append(
            {
                "example_idx": example_idx,
                "question": _format_multiple_choice_question(example["question"], choices),
                "answer": f"{answer_label}. {choices[answer_index]}",
                "gold_final_answer": answer_label,
                "dataset_type": "mmlu_stem",
                "subject": example.get("type"),
                "choices": choices,
                "answer_index": answer_index,
            }
        )
    return prepared


def load_cmath_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else CMATH_DATA_PATH
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        if official_parse_ground_truth is not None:
            try:
                answer_text = official_parse_ground_truth(example, "cmath") or INVALID_ANS
            except Exception:
                answer_text = normalize_final_answer(example.get("answer", ""))
        else:
            answer_text = normalize_final_answer(example.get("answer", ""))
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["question"]).strip(),
                "answer": str(example.get("answer") or "").strip(),
                "gold_final_answer": answer_text,
                "dataset_type": "cmath",
                "grade": example.get("grade"),
                "reasoning_step": example.get("reasoning_step"),
                "num_digits": example.get("num_digits"),
            }
        )
    return prepared


def load_cn_middle_school_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else CN_MIDDLE_SCHOOL_DATA_PATH
    examples = read_jsonl(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        if official_parse_ground_truth is not None:
            try:
                answer_text = official_parse_ground_truth(example, "cn_middle_school") or INVALID_ANS
            except Exception:
                answer_text = normalize_final_answer(
                    example.get("choice_answer") or example.get("answer", "")
                )
        else:
            answer_text = normalize_final_answer(
                example.get("choice_answer") or example.get("answer", "")
            )
        choice_answer = str(example.get("choice_answer") or "").strip()
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["question"]).strip(),
                "answer": str(example.get("answer") or "").strip(),
                "gold_final_answer": answer_text,
                "dataset_type": "cn_middle_school",
                "source_id": example.get("idx"),
                "choice_answer": choice_answer,
                "is_multiple_choice": bool(choice_answer),
            }
        )
    return prepared


def load_aimo_amc_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    dataset_year: Optional[int] = None,
) -> List[Dict]:
    if pd is None:
        raise ImportError("Loading aimo_amc parquet data requires pandas to be installed.")

    path = Path(data_path) if data_path else AIMO_AMC_DATA_PATH
    examples = pd.read_parquet(path)
    if dataset_year is not None:
        year_pattern = fr"{dataset_year}_AMC"
        examples = examples[examples["url"].astype(str).str.contains(year_pattern, regex=True, na=False)]

    rows = examples.to_dict(orient="records")
    subset = rows[start_idx:] if limit is None else rows[start_idx : start_idx + limit]

    prepared = []
    for example_idx, example in enumerate(subset, start=start_idx):
        answer_text = _format_answer_scalar(example.get("answer", ""))
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["problem"]).strip(),
                "answer": answer_text,
                "gold_final_answer": normalize_final_answer(answer_text),
                "dataset_type": "aimo_amc",
                "source_url": str(example.get("url", "")).strip(),
                "dataset_year": dataset_year,
            }
        )
    return prepared


def _extract_year_from_aime_url(url: str) -> Optional[int]:
    match = re.search(r"/(20\d{2})_AIME", url or "")
    return int(match.group(1)) if match else None


def load_aimo_aime_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    dataset_year: Optional[int] = None,
) -> List[Dict]:
    if pd is None:
        raise ImportError("Loading aimo_aime parquet data requires pandas to be installed.")

    if data_path:
        path_parts = [Path(part.strip()) for part in str(data_path).split(",") if part.strip()]
        if len(path_parts) == 1:
            validation_path = path_parts[0]
            aime_2025_path = AIME_2025_DATA_PATH
        elif len(path_parts) == 2:
            validation_path, aime_2025_path = path_parts
        else:
            raise ValueError(
                "For aimo_aime, --data-path must be omitted or contain one or two comma-separated parquet paths."
            )
    else:
        validation_path = AIMO_AIME_DATA_PATH
        aime_2025_path = AIME_2025_DATA_PATH

    combined_rows: List[Dict] = []

    if dataset_year is None or dataset_year <= 2024:
        validation_examples = pd.read_parquet(validation_path)
        validation_examples["dataset_year"] = (
            validation_examples["url"].astype(str).map(_extract_year_from_aime_url)
        )
        if dataset_year is not None:
            validation_examples = validation_examples[validation_examples["dataset_year"] == dataset_year]
        else:
            validation_examples = validation_examples[validation_examples["dataset_year"] == 2024]
        combined_rows.extend(validation_examples.to_dict(orient="records"))

    if dataset_year is None or dataset_year == 2025:
        if aime_2025_path.exists():
            aime_2025_examples = pd.read_parquet(aime_2025_path)
            aime_2025_examples["dataset_year"] = 2025
            combined_rows.extend(aime_2025_examples.to_dict(orient="records"))
        elif dataset_year == 2025:
            raise FileNotFoundError(f"AIME 2025 dataset not found: {aime_2025_path}")

    combined_rows.sort(
        key=lambda row: (
            row.get("dataset_year", 0),
            row.get("problem_idx", row.get("id", 0)),
        )
    )
    subset = combined_rows[start_idx:] if limit is None else combined_rows[start_idx : start_idx + limit]

    prepared = []
    for example_idx, example in enumerate(subset, start=start_idx):
        answer_text = _format_answer_scalar(example.get("answer", ""))
        solution_text = str(example.get("solution", "")).strip()
        question_text = str(example["problem"]).strip()
        prepared.append(
            {
                "example_idx": example_idx,
                "question": question_text,
                "answer": solution_text or answer_text,
                "gold_final_answer": normalize_final_answer(answer_text),
                "dataset_type": "aimo_aime",
                "dataset_year": example.get("dataset_year"),
                "source_url": str(example.get("url", "")).strip(),
                "problem_idx": example.get("problem_idx", example.get("id")),
                "problem_type": (
                    [str(item) for item in example.get("problem_type", [])]
                    if example.get("problem_type") is not None and not isinstance(example.get("problem_type"), str)
                    else example.get("problem_type")
                ),
            }
        )
    return prepared


def _select_indices(
    total: int,
    *,
    limit: Optional[int],
    start_idx: int,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[int]:
    if sample_method == "slice":
        return list(range(start_idx, total if limit is None else min(start_idx + limit, total)))
    if sample_method == "random":
        selected_indices = list(range(total))
        random.Random(sample_seed).shuffle(selected_indices)
        return selected_indices[start_idx:] if limit is None else selected_indices[start_idx : start_idx + limit]
    raise ValueError(f"Unsupported sample_method: {sample_method}")


def load_aime_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    dataset_year: Optional[int] = None,
    dataset_year_min: Optional[int] = None,
    dataset_year_max: Optional[int] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    if pd is None:
        raise ImportError("Loading AIME CSV data requires pandas to be installed.")

    path = Path(data_path) if data_path else AIME_CSV_DATA_PATH
    examples = pd.read_csv(path)
    if dataset_year is not None:
        examples = examples[examples["Year"].astype(int) == dataset_year]
    if dataset_year_min is not None:
        examples = examples[examples["Year"].astype(int) >= dataset_year_min]
    if dataset_year_max is not None:
        examples = examples[examples["Year"].astype(int) <= dataset_year_max]

    rows = examples.to_dict(orient="records")
    selected_indices = _select_indices(
        len(rows),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for local_index in selected_indices:
        example = rows[local_index]
        answer_text = _format_answer_scalar(example.get("Answer", ""))
        prepared.append(
            {
                "example_idx": int(local_index),
                "question": str(example["Question"]).strip(),
                "answer": answer_text,
                "gold_final_answer": normalize_final_answer(answer_text),
                "dataset_type": "aime",
                "dataset_year": int(example.get("Year")),
                "problem_idx": int(example.get("Problem Number")),
                "source_id": str(example.get("ID", "")).strip(),
                "part": "" if pd.isna(example.get("Part")) else str(example.get("Part")).strip(),
            }
        )
    return prepared


def _parse_domain_filter(dataset_domains) -> set[str]:
    if not dataset_domains:
        return set(OMNI_MATH_DEFAULT_DOMAINS)
    if isinstance(dataset_domains, str):
        raw_items = [item.strip() for item in dataset_domains.split(",")]
    else:
        raw_items = [str(item).strip() for item in dataset_domains]

    aliases = {
        "algebra": "Algebra",
        "num.thy": "Number Theory",
        "numthy": "Number Theory",
        "number theory": "Number Theory",
        "number_theory": "Number Theory",
        "combin.": "Combinatorics",
        "combin": "Combinatorics",
        "combinatorics": "Combinatorics",
        "geometry": "Geometry",
    }
    parsed = set()
    for item in raw_items:
        if not item:
            continue
        parsed.add(aliases.get(item.lower(), item))
    return parsed


def _omni_domain_parts(domain_value) -> List[str]:
    if isinstance(domain_value, list):
        raw_domain = domain_value[0] if domain_value else ""
    else:
        raw_domain = str(domain_value or "")
    return [part.strip() for part in raw_domain.split("->") if part.strip()]


def _omni_domain_label(domain_value) -> str:
    parts = _omni_domain_parts(domain_value)
    if len(parts) >= 2 and parts[0] == "Mathematics":
        if parts[1] == "Discrete Mathematics" and len(parts) >= 3 and parts[2] == "Combinatorics":
            return "Combinatorics"
        return parts[1]
    return parts[0] if parts else ""


def load_omni_math_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    dataset_domains=None,
) -> List[Dict]:
    path = Path(data_path) if data_path else OMNI_MATH_DATA_PATH
    examples = read_jsonl(path)
    allowed_domains = _parse_domain_filter(dataset_domains)
    filtered = [
        example
        for example in examples
        if _omni_domain_label(example.get("domain")) in allowed_domains
    ]
    subset = filtered[start_idx:] if limit is None else filtered[start_idx : start_idx + limit]

    prepared = []
    for example_idx, example in enumerate(subset, start=start_idx):
        answer_text = normalize_final_answer(example.get("answer", ""))
        domain_label = _omni_domain_label(example.get("domain"))
        prepared.append(
            {
                "example_idx": example_idx,
                "question": str(example["problem"]).strip(),
                "answer": str(example.get("solution") or example.get("answer") or "").strip(),
                "gold_final_answer": answer_text,
                "dataset_type": "omni_math",
                "domain": example.get("domain"),
                "domain_label": domain_label,
                "difficulty": example.get("difficulty"),
                "source": example.get("source"),
            }
        )
    return prepared


def _join_text_items(value) -> str:
    if isinstance(value, list):
        return "\n\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def load_olympiadbench_examples(
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    path = Path(data_path) if data_path else OLYMPIADBENCH_DATA_PATH
    examples = read_jsonl(path) if path.suffix.lower() == ".jsonl" else read_json(path)
    selected_indices = _select_indices(
        len(examples),
        limit=limit,
        start_idx=start_idx,
        sample_method=sample_method,
        sample_seed=sample_seed,
    )

    prepared = []
    for example_idx in selected_indices:
        example = examples[example_idx]
        context = str(example.get("context") or "").strip()
        question = str(example["question"]).strip()
        question_text = f"{context}\n\n{question}" if context else question
        answer_text = _join_text_items(example.get("final_answer"))
        if official_parse_ground_truth is not None:
            try:
                gold_answer = official_parse_ground_truth(example, "olympiadbench") or INVALID_ANS
            except Exception:
                gold_answer = normalize_final_answer(answer_text)
        else:
            gold_answer = normalize_final_answer(answer_text)
        prepared.append(
            {
                "example_idx": example_idx,
                "question": question_text,
                "answer": _join_text_items(example.get("solution")) or answer_text,
                "gold_final_answer": gold_answer,
                "dataset_type": "olympiadbench",
                "final_answer": example.get("final_answer"),
                "source_id": example.get("id"),
                "subfield": example.get("subfield"),
                "answer_type": example.get("answer_type"),
                "unit": example.get("unit"),
                "is_multiple_answer": example.get("is_multiple_answer"),
            }
        )
    return prepared


def load_examples(
    dataset_type: str = "gsm8k",
    split: str = "train",
    limit: Optional[int] = None,
    start_idx: int = 0,
    data_path: Optional[str] = None,
    dataset_year: Optional[int] = None,
    dataset_year_min: Optional[int] = None,
    dataset_year_max: Optional[int] = None,
    dataset_domains=None,
    sample_method: str = "slice",
    sample_seed: int = 1,
) -> List[Dict]:
    if dataset_type == "gsm8k":
        return load_gsm8k_examples(
            split=split,
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
        )
    if dataset_type == "deepscaler":
        return load_deepscaler_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "math":
        return load_math_examples(
            split=split,
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "college_math":
        return load_college_math_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "minerva_math":
        return load_minerva_math_examples(
            split=split,
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "mmlu_stem":
        return load_mmlu_stem_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "cmath":
        return load_cmath_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "cn_middle_school":
        return load_cn_middle_school_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "aimo_amc":
        return load_aimo_amc_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            dataset_year=dataset_year,
        )
    if dataset_type == "aimo_aime":
        return load_aimo_aime_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            dataset_year=dataset_year,
        )
    if dataset_type == "aime":
        return load_aime_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            dataset_year=dataset_year,
            dataset_year_min=dataset_year_min,
            dataset_year_max=dataset_year_max,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    if dataset_type == "omni_math":
        return load_omni_math_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            dataset_domains=dataset_domains,
        )
    if dataset_type == "olympiadbench":
        return load_olympiadbench_examples(
            limit=limit,
            start_idx=start_idx,
            data_path=data_path,
            sample_method=sample_method,
            sample_seed=sample_seed,
        )
    raise ValueError(f"Unsupported dataset_type: {dataset_type}")
