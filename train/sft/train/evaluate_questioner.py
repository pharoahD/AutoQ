import argparse
import gc
import json
import logging
import random
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "autoq").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate repo root for autoq imports.")


_bootstrap_repo_root()

from autoq.cli_config import add_config_arg, parse_args_with_config
from autoq.conversation import (
    clean_dialogue_summary,
    clean_question,
    clean_solver_reply,
    render_dialogue_context,
    render_final_solver_context,
)
from autoq.data import answers_match, extract_final_answer, load_examples, write_jsonl
from autoq.inference import build_generator, get_generator_name
from autoq.paths import EVAL_DIR, ensure_dir
from autoq.progress import tqdm
from autoq.qwen_math_eval import official_evaluate_predictions, official_extract_answer
from autoq.prompts import (
    FINAL_SOLVER_SYSTEM_PROMPT,
    QWEN25_MATH_COT_SYSTEM_PROMPT,
    get_direct_solver_system_prompt,
    get_final_summary_system_prompt,
    get_questioner_system_prompt,
    get_solver_system_prompt,
    render_direct_solution_user_prompt,
    render_final_solution_user_prompt,
    render_final_summary_user_prompt,
    render_questioner_user_prompt,
    render_qwen25_math_cot_solution_user_prompt,
    render_solver_user_prompt,
)


logging.basicConfig(level=logging.INFO)
warnings.filterwarnings("ignore", category=SyntaxWarning)


def add_model_args(parser: argparse.ArgumentParser, prefix: str, default_name: str) -> None:
    option_prefix = prefix.replace("_", "-")
    parser.add_argument(f"--{option_prefix}-backend", default="openai_compatible")
    parser.add_argument(f"--{option_prefix}-name", default=default_name)
    parser.add_argument(f"--{option_prefix}-model", default="")
    parser.add_argument(f"--{option_prefix}-api-key", default=None)
    parser.add_argument(f"--{option_prefix}-base-url", default=None)
    parser.add_argument(f"--{option_prefix}-request-timeout", type=int, default=120)
    parser.add_argument(f"--{option_prefix}-cache-dir", default=None)
    parser.add_argument(f"--{option_prefix}-device-map", default="auto")
    parser.add_argument(f"--{option_prefix}-torch-dtype", default="float16")
    parser.add_argument(f"--{option_prefix}-load-in-8bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(f"--{option_prefix}-tensor-parallel-size", type=int, default=1)
    parser.add_argument(f"--{option_prefix}-pipeline-parallel-size", type=int, default=1)
    parser.add_argument(f"--{option_prefix}-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(f"--{option_prefix}-trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(f"--{option_prefix}-enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(f"--{option_prefix}-apply-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(f"--{option_prefix}-seed", type=int, default=1)


def build_model_config(
    args: argparse.Namespace,
    prefix: str,
    *,
    optional: bool = False,
) -> Optional[Dict]:
    backend = getattr(args, f"{prefix}_backend")
    model_value = getattr(args, f"{prefix}_model")
    if optional and not model_value:
        return None

    config = {
        "backend": backend,
        "name": getattr(args, f"{prefix}_name"),
        "seed": getattr(args, f"{prefix}_seed"),
    }

    if backend == "openai_compatible":
        if not model_value:
            raise ValueError(f"--{prefix}-model is required for openai_compatible backend")
        config.update(
            {
                "model_name": model_value,
                "api_key": getattr(args, f"{prefix}_api_key"),
                "base_url": getattr(args, f"{prefix}_base_url"),
                "request_timeout": getattr(args, f"{prefix}_request_timeout"),
                "completion_config": {},
            }
        )
    elif backend == "huggingface":
        if not model_value:
            raise ValueError(f"--{prefix}-model is required for huggingface backend")
        config.update(
            {
                "pretrained_model_name_or_path": model_value,
                "cache_dir": getattr(args, f"{prefix}_cache_dir"),
                "device_map": getattr(args, f"{prefix}_device_map"),
                "load_in_8bit": getattr(args, f"{prefix}_load_in_8bit"),
                "torch_dtype": getattr(args, f"{prefix}_torch_dtype"),
                "apply_chat_template": getattr(args, f"{prefix}_apply_chat_template"),
            }
        )
    elif backend == "vllm":
        if not model_value:
            raise ValueError(f"--{prefix}-model is required for vllm backend")
        config.update(
            {
                "pretrained_model_name_or_path": model_value,
                "cache_dir": getattr(args, f"{prefix}_cache_dir"),
                "torch_dtype": getattr(args, f"{prefix}_torch_dtype"),
                "tensor_parallel_size": getattr(args, f"{prefix}_tensor_parallel_size"),
                "pipeline_parallel_size": getattr(args, f"{prefix}_pipeline_parallel_size"),
                "gpu_memory_utilization": getattr(args, f"{prefix}_gpu_memory_utilization"),
                "trust_remote_code": getattr(args, f"{prefix}_trust_remote_code"),
                "enforce_eager": getattr(args, f"{prefix}_enforce_eager"),
                "apply_chat_template": getattr(args, f"{prefix}_apply_chat_template"),
            }
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}. Use 'huggingface', 'vllm', or 'openai_compatible'.")

    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained questioner by final-answer quality on held-out math problems."
    )
    add_config_arg(parser)
    parser.add_argument("--run-name", default="gsm8k-eval")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--dataset-type",
        choices=[
            "gsm8k",
            "deepscaler",
            "math",
            "college_math",
            "minerva_math",
            "mmlu_stem",
            "cmath",
            "cn_middle_school",
            "aimo_amc",
            "aimo_aime",
            "aime",
            "omni_math",
            "olympiadbench",
        ],
        default="gsm8k",
    )
    parser.add_argument(
        "--prompt-dataset-type",
        choices=[
            "gsm8k",
            "deepscaler",
            "math",
            "college_math",
            "minerva_math",
            "mmlu_stem",
            "cmath",
            "cn_middle_school",
            "aimo_amc",
            "aimo_aime",
            "aime",
            "omni_math",
            "olympiadbench",
        ],
        default=None,
        help="Dataset prompt style to use. Defaults to --dataset-type while keeping data loading unchanged.",
    )
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--dataset-year", type=int, default=None)
    parser.add_argument("--dataset-year-min", type=int, default=None)
    parser.add_argument("--dataset-year-max", type=int, default=None)
    parser.add_argument("--dataset-domains", default=None)
    parser.add_argument("--sample-method", choices=["slice", "random"], default="slice")
    parser.add_argument("--sample-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--k-candidates", type=int, default=5)
    parser.add_argument("--min-turns", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument(
        "--initial-direct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a direct solver attempt before the first question and include it as dialogue context.",
    )
    parser.add_argument(
        "--initial-direct-prompt-style",
        choices=["project", "qwen25_math"],
        default="qwen25_math",
        help="Prompt style for the initial direct solver attempt.",
    )
    parser.add_argument(
        "--final-include-initial-direct",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the full initial direct attempt in the final solver context.",
    )
    parser.add_argument("--min-consensus-count", type=int, default=3)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument(
        "--include-all-candidates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to store all candidate dialogues in the per-example output.",
    )
    parser.add_argument(
        "--run-questioner",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to evaluate the questioner path. Disable to run only configured baselines.",
    )
    parser.add_argument("--questioner-max-new-tokens", type=int, default=96)
    parser.add_argument("--questioner-temperature", type=float, default=0.9)
    parser.add_argument("--questioner-top-p", type=float, default=0.95)
    parser.add_argument("--solver-max-new-tokens", type=int, default=160)
    parser.add_argument("--solver-temperature", type=float, default=0.2)
    parser.add_argument("--solver-top-p", type=float, default=0.95)
    parser.add_argument("--summary-max-new-tokens", type=int, default=128)
    parser.add_argument("--summary-temperature", type=float, default=0.0)
    parser.add_argument("--summary-top-p", type=float, default=1.0)
    parser.add_argument(
        "--use-summarizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Summarize the dialogue before the final solver pass. Disable with "
            "--no-use-summarizer to pass the raw question-answer transcript instead."
        ),
    )
    parser.add_argument("--final-max-new-tokens", type=int, default=512)
    parser.add_argument("--final-temperature", type=float, default=0.0)
    parser.add_argument("--final-top-p", type=float, default=1.0)
    parser.add_argument("--final-repetition-penalty", type=float, default=None)
    parser.add_argument("--final-no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--generation-batch-size", type=int, default=16)
    parser.add_argument(
        "--official-qwen-eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-score generated baseline outputs with the official Qwen evaluate.py.",
    )
    parser.add_argument("--official-qwen-prompt-type", default="qwen25-math-cot")

    add_model_args(parser, "questioner", "questioner")
    add_model_args(parser, "baseline", "baseline-questioner")
    add_model_args(parser, "direct_baseline", "direct-math-baseline")
    add_model_args(parser, "cot_baseline", "cot-math-baseline")
    add_model_args(parser, "solver", "solver")
    add_model_args(parser, "summarizer", "summary-solver")
    return parse_args_with_config(parser, section="evaluate")


def _render_initial_direct_prompt(question: str, prompt_dataset_type: str, args: argparse.Namespace) -> Tuple[str, str]:
    if args.initial_direct_prompt_style == "qwen25_math":
        return (
            QWEN25_MATH_COT_SYSTEM_PROMPT,
            render_qwen25_math_cot_solution_user_prompt(
                question=question,
                dataset_type=prompt_dataset_type,
            ),
        )
    return (
        get_direct_solver_system_prompt(prompt_dataset_type),
        render_direct_solution_user_prompt(
            question=question,
            dataset_type=prompt_dataset_type,
        ),
    )


def _render_raw_final_solver_context(
    turns: List[Dict],
    *,
    initial_direct_solution: str | None = None,
    initial_direct_answer: str | None = None,
    initial_attempt_type: str = "direct",
    include_initial_direct: bool = True,
) -> str:
    """Render unsummarized dialogue while preserving the initial-attempt policy."""
    pieces = []
    attempt_name = "direct"
    if include_initial_direct and initial_direct_solution:
        pieces.append(
            render_dialogue_context(
                [],
                initial_direct_solution=initial_direct_solution,
                initial_direct_answer=initial_direct_answer,
                initial_attempt_type=initial_attempt_type,
            )
        )
    elif initial_direct_answer:
        pieces.append(f"Initial {attempt_name} candidate answer: {initial_direct_answer}")

    raw_dialogue = render_dialogue_context(turns)
    if raw_dialogue:
        pieces.append(f"Raw question-answer dialogue:\n{raw_dialogue}")
    return "\n\n".join(pieces)

def _generate_candidate(
    example: Dict,
    candidate_id: int,
    args: argparse.Namespace,
    questioner,
    solver,
    summarizer,
) -> Dict:
    turns: List[Dict] = []
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    initial_direct_solution = ""
    initial_direct_predicted_answer = None
    initial_attempt_type = "direct"
    if args.initial_direct:
        initial_system_prompt, initial_user_prompt = _render_initial_direct_prompt(
            question=example["question"],
            prompt_dataset_type=prompt_dataset_type,
            args=args,
        )
        initial_direct_solution = solver.generate(
            system_prompt=initial_system_prompt,
            user_prompt=initial_user_prompt,
            max_new_tokens=args.final_max_new_tokens,
            temperature=args.final_temperature,
            top_p=args.final_top_p,
            repetition_penalty=args.final_repetition_penalty,
            no_repeat_ngram_size=args.final_no_repeat_ngram_size,
            seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 7,
        ).strip()
        initial_direct_predicted_answer = extract_final_answer(
            initial_direct_solution,
            dataset_type=prompt_dataset_type,
        )

    min_turns = args.max_turns if args.min_turns is None else args.min_turns
    if min_turns > args.max_turns:
        raise ValueError("--min-turns cannot be greater than --max-turns")
    candidate_turns = random.Random(
        args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 17
    ).randint(min_turns, args.max_turns)
    for turn_index in range(1, candidate_turns + 1):
        transcript = render_dialogue_context(
            turns,
            initial_direct_solution=initial_direct_solution,
            initial_direct_answer=initial_direct_predicted_answer,
            initial_attempt_type=initial_attempt_type,
        )
        question = questioner.generate(
            system_prompt=get_questioner_system_prompt(prompt_dataset_type),
            user_prompt=render_questioner_user_prompt(
                question=example["question"],
                transcript=transcript,
                turn_index=turn_index,
                max_turns=candidate_turns,
                dataset_type=prompt_dataset_type,
            ),
            max_new_tokens=args.questioner_max_new_tokens,
            temperature=args.questioner_temperature,
            top_p=args.questioner_top_p,
            seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + turn_index,
        )
        question = clean_question(question)

        solver_response = solver.generate(
            system_prompt=get_solver_system_prompt(prompt_dataset_type),
            user_prompt=render_solver_user_prompt(
                question=example["question"],
                transcript=transcript,
                latest_question=question,
                dataset_type=prompt_dataset_type,
            ),
            max_new_tokens=args.solver_max_new_tokens,
            temperature=args.solver_temperature,
            top_p=args.solver_top_p,
            seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + turn_index,
        )
        answer = clean_solver_reply(solver_response)

        turns.append(
            {
                "turn_index": turn_index,
                "question": question,
                "answer": answer,
            }
        )

    final_transcript = render_dialogue_context(
        turns,
        initial_direct_solution=initial_direct_solution,
        initial_direct_answer=initial_direct_predicted_answer,
        initial_attempt_type=initial_attempt_type,
    )
    if args.use_summarizer:
        dialogue_summary = summarizer.generate(
            system_prompt=get_final_summary_system_prompt(prompt_dataset_type),
            user_prompt=render_final_summary_user_prompt(
                question=example["question"],
                transcript=final_transcript,
                dataset_type=prompt_dataset_type,
            ),
            max_new_tokens=args.summary_max_new_tokens,
            temperature=args.summary_temperature,
            top_p=args.summary_top_p,
            seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 98,
        )
        dialogue_summary = clean_dialogue_summary(dialogue_summary)
        final_history = render_final_solver_context(
            dialogue_summary=dialogue_summary,
            final_transcript=final_transcript,
            initial_direct_solution=initial_direct_solution,
            initial_direct_answer=initial_direct_predicted_answer,
            initial_attempt_type=initial_attempt_type,
            include_initial_direct=args.final_include_initial_direct,
        )
    else:
        dialogue_summary = ""
        final_history = _render_raw_final_solver_context(
            turns,
            initial_direct_solution=initial_direct_solution,
            initial_direct_answer=initial_direct_predicted_answer,
            initial_attempt_type=initial_attempt_type,
            include_initial_direct=args.final_include_initial_direct,
        )
    final_solution = solver.generate(
        system_prompt=FINAL_SOLVER_SYSTEM_PROMPT,
        user_prompt=render_final_solution_user_prompt(
            question=example["question"],
            transcript=final_history,
            dataset_type=prompt_dataset_type,
        ),
        max_new_tokens=args.final_max_new_tokens,
        temperature=args.final_temperature,
        top_p=args.final_top_p,
        repetition_penalty=args.final_repetition_penalty,
        no_repeat_ngram_size=args.final_no_repeat_ngram_size,
        seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 99,
    ).strip()
    predicted_answer = extract_final_answer(final_solution, dataset_type=prompt_dataset_type)

    candidate = {
        "candidate_id": candidate_id,
        "max_turns": candidate_turns,
        "turns": turns,
        "dialogue_summary": dialogue_summary,
        "final_solution": final_solution,
        "predicted_answer": predicted_answer,
        "is_correct": _score_answer_without_duplicate_math_eval(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }
    if args.initial_direct:
        candidate.update(
            {
                "initial_attempt_type": initial_attempt_type,
                "initial_direct_solution": initial_direct_solution,
                "initial_direct_predicted_answer": initial_direct_predicted_answer,
                "initial_direct_is_correct": _score_answer_without_duplicate_math_eval(
                    initial_direct_predicted_answer,
                    example["gold_final_answer"],
                    dataset_type=prompt_dataset_type,
                ),
            }
        )
    return candidate


def _batched_generate(
    generator,
    prompts: List[Tuple[str, Any]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    no_repeat_ngram_size: Optional[int] = None,
    batch_size: int = 16,
) -> List[str]:
    outputs: List[str] = []
    effective_batch_size = max(1, batch_size)
    for start in range(0, len(prompts), effective_batch_size):
        batch = prompts[start : start + effective_batch_size]
        outputs.extend(
            generator.generate_batch(
                batch,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
        )
    return outputs


def _candidate_turn_count(example: Dict, candidate_id: int, args: argparse.Namespace) -> int:
    min_turns = args.max_turns if args.min_turns is None else args.min_turns
    if min_turns > args.max_turns:
        raise ValueError("--min-turns cannot be greater than --max-turns")
    return random.Random(
        args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 17
    ).randint(min_turns, args.max_turns)


def _new_dialogue_candidate_state(
    example: Dict,
    candidate_id: int,
    args: argparse.Namespace,
    prompt_dataset_type: str,
) -> Dict[str, Any]:
    return {
        "example": example,
        "candidate_id": candidate_id,
        "prompt_dataset_type": prompt_dataset_type,
        "candidate_turns": _candidate_turn_count(example, candidate_id, args),
        "turns": [],
        "initial_attempt_type": "direct",
        "initial_direct_solution": "",
        "initial_direct_predicted_answer": None,
        "dialogue_summary": "",
        "final_solution": "",
        "predicted_answer": None,
    }

def _finalize_dialogue_candidate(state: Dict[str, Any], args: argparse.Namespace) -> Dict:
    example = state["example"]
    prompt_dataset_type = state["prompt_dataset_type"]
    predicted_answer = state["predicted_answer"]
    candidate = {
        "candidate_id": state["candidate_id"],
        "max_turns": state["candidate_turns"],
        "turns": state["turns"],
        "dialogue_summary": state["dialogue_summary"],
        "final_solution": state["final_solution"],
        "predicted_answer": predicted_answer,
        "is_correct": _score_answer_without_duplicate_math_eval(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }
    if args.initial_direct:
        initial_direct_predicted_answer = state["initial_direct_predicted_answer"]
        candidate.update(
            {
                "initial_attempt_type": state["initial_attempt_type"],
                "initial_direct_solution": state["initial_direct_solution"],
                "initial_direct_predicted_answer": initial_direct_predicted_answer,
                "initial_direct_is_correct": _score_answer_without_duplicate_math_eval(
                    initial_direct_predicted_answer,
                    example["gold_final_answer"],
                    dataset_type=prompt_dataset_type,
                ),
            }
        )
    return candidate

def _generate_direct_candidate(
    example: Dict,
    candidate_id: int,
    args: argparse.Namespace,
    direct_solver,
) -> Dict:
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    final_solution = direct_solver.generate(
        system_prompt=get_direct_solver_system_prompt(prompt_dataset_type),
        user_prompt=render_direct_solution_user_prompt(
            question=example["question"],
            dataset_type=prompt_dataset_type,
        ),
        max_new_tokens=args.final_max_new_tokens,
        temperature=args.final_temperature,
        top_p=args.final_top_p,
        repetition_penalty=args.final_repetition_penalty,
        no_repeat_ngram_size=args.final_no_repeat_ngram_size,
        seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 199,
    ).strip()
    predicted_answer = extract_final_answer(final_solution, dataset_type=prompt_dataset_type)

    return {
        "candidate_id": candidate_id,
        "turns": [],
        "final_solution": final_solution,
        "predicted_answer": predicted_answer,
        "is_correct": _score_answer_without_duplicate_math_eval(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }


def _build_direct_prompt(example: Dict, args: argparse.Namespace) -> Tuple[str, str]:
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    return (
        get_direct_solver_system_prompt(prompt_dataset_type),
        render_direct_solution_user_prompt(
            question=example["question"],
            dataset_type=prompt_dataset_type,
        ),
    )


def _generate_cot_candidate(
    example: Dict,
    candidate_id: int,
    args: argparse.Namespace,
    cot_solver,
) -> Dict:
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    system_prompt = QWEN25_MATH_COT_SYSTEM_PROMPT
    user_prompt = render_qwen25_math_cot_solution_user_prompt(
        question=example["question"],
        dataset_type=prompt_dataset_type,
    )
    final_solution = cot_solver.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_new_tokens=args.final_max_new_tokens,
        temperature=args.final_temperature,
        top_p=args.final_top_p,
        repetition_penalty=args.final_repetition_penalty,
        no_repeat_ngram_size=args.final_no_repeat_ngram_size,
        seed=args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 299,
    ).strip()
    predicted_answer = extract_final_answer(final_solution, dataset_type=prompt_dataset_type)

    return {
        "candidate_id": candidate_id,
        "turns": [],
        "final_solution": final_solution,
        "predicted_answer": predicted_answer,
        "is_correct": _score_answer_without_duplicate_math_eval(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }


def _build_cot_prompt(example: Dict, args: argparse.Namespace) -> Tuple[str, str]:
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    return (
        QWEN25_MATH_COT_SYSTEM_PROMPT,
        render_qwen25_math_cot_solution_user_prompt(
            question=example["question"],
            dataset_type=prompt_dataset_type,
        ),
    )


def _answer_consensus_vote(candidates: List[Dict], min_consensus_count: int) -> Dict:
    grouped: Dict[str, List[Dict]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.get("predicted_answer"), []).append(candidate)

    ranked_answers = sorted(
        grouped.items(),
        key=lambda item: (len(item[1]), item[0] or ""),
        reverse=True,
    )
    top_answer, top_candidates = ranked_answers[0]
    top_count = len(top_candidates)
    retained = top_count >= min_consensus_count
    retained_candidate_ids = [candidate["candidate_id"] for candidate in top_candidates] if retained else []
    best_candidate_id = min(retained_candidate_ids) if retained_candidate_ids else None

    best_candidate = None
    if best_candidate_id is not None:
        best_candidate = next(candidate for candidate in candidates if candidate["candidate_id"] == best_candidate_id)

    return {
        "consensus_answer": top_answer,
        "consensus_count": top_count,
        "retained": retained,
        "retained_candidate_ids": retained_candidate_ids,
        "best_candidate_id": best_candidate_id,
        "best_candidate": best_candidate,
        "answer_counts": {
            str(answer): len(answer_candidates)
            for answer, answer_candidates in ranked_answers
        },
    }


def _summarize_example(
    example: Dict,
    candidates: List[Dict],
    consensus: Dict,
    *,
    include_all_candidates: bool,
    dataset_type: str,
) -> Dict:
    best_candidate = consensus["best_candidate"]
    any_candidate_correct = any(candidate["is_correct"] for candidate in candidates)
    representative_is_correct = bool(best_candidate and best_candidate["is_correct"])
    consensus_is_correct = bool(
        consensus["retained"] and best_candidate and best_candidate["is_correct"]
    )
    correct_candidate_count = sum(candidate["is_correct"] for candidate in candidates)
    invalid_answer_count = sum(candidate["predicted_answer"] == "[invalid]" for candidate in candidates)

    summary = {
        "example_idx": example["example_idx"],
        "question": example["question"],
        "gold_final_answer": example["gold_final_answer"],
        "consensus_answer": consensus["consensus_answer"],
        "consensus_count": consensus["consensus_count"],
        "answer_counts": consensus["answer_counts"],
        "retained": consensus["retained"],
        "retained_candidate_ids": consensus["retained_candidate_ids"],
        "best_candidate_id": consensus["best_candidate_id"],
        "consensus_is_correct": consensus_is_correct,
        "representative_is_correct": representative_is_correct,
        "any_candidate_correct": any_candidate_correct,
        "correct_candidate_count": correct_candidate_count,
        "candidate_accuracy": (correct_candidate_count / len(candidates)) if candidates else 0.0,
        "invalid_answer_count": invalid_answer_count,
        "representative_candidate": best_candidate,
    }
    if include_all_candidates:
        summary["candidates"] = candidates
    return summary


def _score_answer_without_duplicate_math_eval(
    predicted: str,
    gold: str,
    *,
    dataset_type: str,
) -> bool:
    """Defer MATH correctness to the official batched Qwen evaluator."""
    if dataset_type == "math":
        return False
    return answers_match(predicted, gold, dataset_type=dataset_type)


def _official_math_sample(example: Dict, prediction: str, index: int) -> Dict:
    sample = {
        "idx": index,
        "question": example["question"],
        "pred": [prediction],
    }
    if example.get("answer"):
        sample["solution"] = example["answer"]
    else:
        sample["gt_cot"] = f"\\boxed{{{example.get('gold_final_answer', '')}}}"
        sample["gt"] = example.get("gold_final_answer", "")
    for key in ("level", "type", "subject", "final_answer"):
        if example.get(key) is not None:
            sample[key] = example[key]
    return sample


def _apply_official_math_candidate_scores(
    *,
    examples: List[Dict],
    candidates_by_example: Dict[int, List[Dict]],
    dataset_type: str,
    prompt_type: str,
) -> Optional[Dict]:
    """Score MATH candidates only through Qwen's official evaluate.py."""
    if dataset_type != "math":
        return None
    example_by_idx = {example["example_idx"]: example for example in examples}

    final_samples = []
    final_targets = []
    initial_samples = []
    initial_targets = []
    for example_idx, candidates in candidates_by_example.items():
        example = example_by_idx[example_idx]
        for candidate in candidates:
            final_targets.append(candidate)
            final_samples.append(
                _official_math_sample(example, candidate.get("predicted_answer") or "", len(final_samples))
            )
            if "initial_predicted_answer" in candidate:
                initial_targets.append((candidate, "initial_is_correct"))
                initial_samples.append(
                    _official_math_sample(
                        example,
                        candidate.get("initial_predicted_answer") or "",
                        len(initial_samples),
                    )
                )
            elif "initial_direct_predicted_answer" in candidate:
                initial_targets.append((candidate, "initial_direct_is_correct"))
                initial_samples.append(
                    _official_math_sample(
                        example,
                        candidate.get("initial_direct_predicted_answer") or "",
                        len(initial_samples),
                    )
                )

    logging.info("Scoring %s final MATH candidates with official Qwen evaluate.py.", len(final_samples))
    scored_final, final_result = official_evaluate_predictions(
        final_samples,
        dataset_type,
        prompt_type=prompt_type,
    )
    for candidate, scored in zip(final_targets, scored_final):
        candidate["is_correct"] = bool(scored.get("score", [False])[0])

    if initial_samples:
        hidden_output = StringIO()
        with redirect_stdout(hidden_output), redirect_stderr(hidden_output):
            scored_initial, _ = official_evaluate_predictions(
                initial_samples,
                dataset_type,
                prompt_type=prompt_type,
            )
        for (candidate, field), scored in zip(initial_targets, scored_initial):
            candidate[field] = bool(scored.get("score", [False])[0])
    return final_result


def _finalize_summary(model_name: str, examples: List[Dict], *, min_consensus_count: int, k_candidates: int) -> Dict:
    total = len(examples)
    retained_count = sum(example["retained"] for example in examples)
    consensus_correct_count = sum(example["consensus_is_correct"] for example in examples)
    representative_correct_count = sum(example["representative_is_correct"] for example in examples)
    oracle_any_correct_count = sum(example["any_candidate_correct"] for example in examples)
    total_candidate_count = sum(
        sum(example["answer_counts"].values()) for example in examples
    )
    correct_candidate_count = sum(example.get("correct_candidate_count", 0) for example in examples)
    invalid_example_count = sum(example["invalid_answer_count"] > 0 for example in examples)

    return {
        "model_name": model_name,
        "num_examples": total,
        "k_candidates": k_candidates,
        "min_consensus_count": min_consensus_count,
        "retained_examples": retained_count,
        "retained_rate": (retained_count / total) if total else 0.0,
        "consensus_correct_examples": consensus_correct_count,
        "consensus_accuracy_all": (consensus_correct_count / total) if total else 0.0,
        "retained_accuracy": (consensus_correct_count / retained_count) if retained_count else 0.0,
        "representative_accuracy_all": (representative_correct_count / total) if total else 0.0,
        "oracle_any_correct_rate": (oracle_any_correct_count / total) if total else 0.0,
        "candidate_correct_count": correct_candidate_count,
        "total_candidate_count": total_candidate_count,
        "candidate_accuracy_all": (
            correct_candidate_count / total_candidate_count if total_candidate_count else 0.0
        ),
        "invalid_answer_example_rate": (invalid_example_count / total) if total else 0.0,
        "mean_consensus_count": (
            sum(example["consensus_count"] for example in examples) / total if total else 0.0
        ),
    }


def _run_evaluation(
    *,
    label: str,
    model_cfg: Dict,
    args: argparse.Namespace,
    examples: List[Dict],
    candidate_factory,
    display_turns: int,
    prebuilt_model=None,
) -> Tuple[Dict, List[Dict]]:
    if prebuilt_model is None:
        logging.info("Loading %s model: %s", label, get_generator_name(model_cfg))
        model = build_generator(model_cfg)
        owns_model = True
    else:
        logging.info("Using preloaded %s model: %s", label, get_generator_name(model_cfg))
        model = prebuilt_model
        owns_model = False
    try:
        example_results = []
        total_candidates = len(examples) * args.k_candidates
        with tqdm(total=total_candidates, desc=f"Eval {label}", unit="cand", colour="cyan") as progress:
            for example in examples:
                progress.set_postfix(example=example["example_idx"], turns=display_turns)
                candidates = []
                for candidate_id in range(args.k_candidates):
                    candidates.append(candidate_factory(example, candidate_id, model))
                    progress.update(1)
                consensus = _answer_consensus_vote(candidates, args.min_consensus_count)
                example_results.append(
                    _summarize_example(
                        example,
                        candidates,
                        consensus,
                        include_all_candidates=args.include_all_candidates,
                        dataset_type=args.prompt_dataset_type or args.dataset_type,
                    )
                )

        summary = _finalize_summary(
            model_name=get_generator_name(model_cfg),
            examples=example_results,
            min_consensus_count=args.min_consensus_count,
            k_candidates=args.k_candidates,
        )
        return summary, example_results
    finally:
        if owns_model:
            del model
            _clear_memory()


def _run_staged_dialogue_evaluation(
    *,
    label: str,
    questioner_cfg: Optional[Dict],
    solver_cfg: Dict,
    summarizer_cfg: Dict,
    args: argparse.Namespace,
    examples: List[Dict],
) -> Tuple[Dict, List[Dict]]:
    if questioner_cfg is None:
        raise ValueError("A questioner model is required for dialogue evaluation")

    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    states_by_example: Dict[int, List[Dict[str, Any]]] = {example["example_idx"]: [] for example in examples}
    states: List[Dict[str, Any]] = []
    for example in examples:
        for candidate_id in range(args.k_candidates):
            state = _new_dialogue_candidate_state(example, candidate_id, args, prompt_dataset_type)
            states.append(state)
            states_by_example[example["example_idx"]].append(state)

    total_candidates = len(states)
    with tqdm(total=total_candidates, desc=f"Eval {label}", unit="cand", colour="cyan") as progress:
        if args.initial_direct:
            logging.info(
                "[%s] Loading solver for initial direct stage: %s",
                label,
                get_generator_name(solver_cfg),
            )
            solver = build_generator(solver_cfg)
            try:
                prompts = [
                    _render_initial_direct_prompt(
                        question=state["example"]["question"],
                        prompt_dataset_type=state["prompt_dataset_type"],
                        args=args,
                    )
                    for state in states
                ]
                outputs = _batched_generate(
                    solver,
                    prompts,
                    max_new_tokens=args.final_max_new_tokens,
                    temperature=args.final_temperature,
                    top_p=args.final_top_p,
                    seed=args.seed + 7,
                    repetition_penalty=args.final_repetition_penalty,
                    no_repeat_ngram_size=args.final_no_repeat_ngram_size,
                    batch_size=args.generation_batch_size,
                )
                for state, output in zip(states, outputs):
                    state["initial_direct_solution"] = output.strip()
                    state["initial_direct_predicted_answer"] = extract_final_answer(
                        state["initial_direct_solution"],
                        dataset_type=state["prompt_dataset_type"],
                    )
            finally:
                del solver
                _clear_memory()

        for turn_index in range(1, args.max_turns + 1):
            active_states = [state for state in states if state["candidate_turns"] >= turn_index]
            if not active_states:
                continue

            transcripts = []
            for state in active_states:
                transcripts.append(
                    render_dialogue_context(
                        state["turns"],
                        initial_direct_solution=state["initial_direct_solution"],
                        initial_direct_answer=state["initial_direct_predicted_answer"],
                        initial_attempt_type=state["initial_attempt_type"],
                    )
                )

            logging.info(
                "[%s] Loading questioner for turn %s/%s: %s",
                label,
                turn_index,
                args.max_turns,
                get_generator_name(questioner_cfg),
            )
            questioner = build_generator(questioner_cfg)
            try:
                question_prompts = []
                for state, transcript in zip(active_states, transcripts):
                    question_prompts.append(
                        (
                            get_questioner_system_prompt(state["prompt_dataset_type"]),
                            render_questioner_user_prompt(
                                question=state["example"]["question"],
                                transcript=transcript,
                                turn_index=turn_index,
                                max_turns=state["candidate_turns"],
                                dataset_type=state["prompt_dataset_type"],
                            ),
                        )
                    )
                questions = _batched_generate(
                    questioner,
                    question_prompts,
                    max_new_tokens=args.questioner_max_new_tokens,
                    temperature=args.questioner_temperature,
                    top_p=args.questioner_top_p,
                    seed=args.seed + turn_index,
                    batch_size=args.generation_batch_size,
                )
                cleaned_questions = [clean_question(question) for question in questions]
            finally:
                del questioner
                _clear_memory()

            logging.info(
                "[%s] Loading solver for turn %s/%s answers: %s",
                label,
                turn_index,
                args.max_turns,
                get_generator_name(solver_cfg),
            )
            solver = build_generator(solver_cfg)
            try:
                solver_prompts = [
                    (
                        get_solver_system_prompt(state["prompt_dataset_type"]),
                        render_solver_user_prompt(
                            question=state["example"]["question"],
                            transcript=transcript,
                            latest_question=latest_question,
                            dataset_type=state["prompt_dataset_type"],
                        ),
                    )
                    for state, transcript, latest_question in zip(active_states, transcripts, cleaned_questions)
                ]
                solver_outputs = _batched_generate(
                    solver,
                    solver_prompts,
                    max_new_tokens=args.solver_max_new_tokens,
                    temperature=args.solver_temperature,
                    top_p=args.solver_top_p,
                    seed=args.seed + turn_index,
                    batch_size=args.generation_batch_size,
                )
                for state, latest_question, solver_output in zip(
                    active_states,
                    cleaned_questions,
                    solver_outputs,
                ):
                    state["turns"].append(
                        {
                            "turn_index": turn_index,
                            "question": latest_question,
                            "answer": clean_solver_reply(solver_output),
                        }
                    )
            finally:
                del solver
                _clear_memory()

        final_transcripts = []
        for state in states:
            final_transcripts.append(
                render_dialogue_context(
                    state["turns"],
                    initial_direct_solution=state["initial_direct_solution"],
                    initial_direct_answer=state["initial_direct_predicted_answer"],
                    initial_attempt_type=state["initial_attempt_type"],
                )
            )

        if args.use_summarizer:
            logging.info("[%s] Loading summarizer stage: %s", label, get_generator_name(summarizer_cfg))
            summarizer = build_generator(summarizer_cfg)
            try:
                summary_prompts = [
                    (
                        get_final_summary_system_prompt(state["prompt_dataset_type"]),
                        render_final_summary_user_prompt(
                            question=state["example"]["question"],
                            transcript=final_transcript,
                            dataset_type=state["prompt_dataset_type"],
                        ),
                    )
                    for state, final_transcript in zip(states, final_transcripts)
                ]
                summaries = _batched_generate(
                    summarizer,
                    summary_prompts,
                    max_new_tokens=args.summary_max_new_tokens,
                    temperature=args.summary_temperature,
                    top_p=args.summary_top_p,
                    seed=args.seed + 98,
                    batch_size=args.generation_batch_size,
                )
                for state, summary in zip(states, summaries):
                    state["dialogue_summary"] = clean_dialogue_summary(summary)
            finally:
                del summarizer
                _clear_memory()
        else:
            logging.info("[%s] Skipping summarizer; passing raw dialogue to the final solver.", label)

        logging.info("[%s] Loading solver for final answer stage: %s", label, get_generator_name(solver_cfg))
        solver = build_generator(solver_cfg)
        try:
            final_prompts = []
            for state, final_transcript in zip(states, final_transcripts):
                if args.use_summarizer:
                    final_history = render_final_solver_context(
                        dialogue_summary=state["dialogue_summary"],
                        final_transcript=final_transcript,
                        initial_direct_solution=state["initial_direct_solution"],
                        initial_direct_answer=state["initial_direct_predicted_answer"],
                        initial_attempt_type=state["initial_attempt_type"],
                        include_initial_direct=args.final_include_initial_direct,
                    )
                else:
                    final_history = _render_raw_final_solver_context(
                        state["turns"],
                        initial_direct_solution=state["initial_direct_solution"],
                        initial_direct_answer=state["initial_direct_predicted_answer"],
                        initial_attempt_type=state["initial_attempt_type"],
                        include_initial_direct=args.final_include_initial_direct,
                    )
                final_prompts.append(
                    (
                        FINAL_SOLVER_SYSTEM_PROMPT,
                        render_final_solution_user_prompt(
                            question=state["example"]["question"],
                            transcript=final_history,
                            dataset_type=state["prompt_dataset_type"],
                        ),
                    )
                )
            final_solutions = _batched_generate(
                solver,
                final_prompts,
                max_new_tokens=args.final_max_new_tokens,
                temperature=args.final_temperature,
                top_p=args.final_top_p,
                seed=args.seed + 99,
                repetition_penalty=args.final_repetition_penalty,
                no_repeat_ngram_size=args.final_no_repeat_ngram_size,
                batch_size=args.generation_batch_size,
            )
            for state, final_solution in zip(states, final_solutions):
                state["final_solution"] = final_solution.strip()
                state["predicted_answer"] = extract_final_answer(
                    state["final_solution"],
                    dataset_type=state["prompt_dataset_type"],
                )
                progress.update(1)
        finally:
            del solver
            _clear_memory()

    finalized_candidates_by_example = {
        example["example_idx"]: [
            _finalize_dialogue_candidate(state, args)
            for state in states_by_example[example["example_idx"]]
        ]
        for example in examples
    }
    official_math_result = _apply_official_math_candidate_scores(
        examples=examples,
        candidates_by_example=finalized_candidates_by_example,
        dataset_type=prompt_dataset_type,
        prompt_type=args.official_qwen_prompt_type,
    )
    example_results = []
    with tqdm(total=len(examples), desc=f"Score {label}", unit="ex", colour="green") as progress:
        for example in examples:
            progress.set_postfix(example=example["example_idx"])
            candidates = finalized_candidates_by_example[example["example_idx"]]
            consensus = _answer_consensus_vote(candidates, args.min_consensus_count)
            example_results.append(
                _summarize_example(
                    example,
                    candidates,
                    consensus,
                    include_all_candidates=args.include_all_candidates,
                    dataset_type=prompt_dataset_type,
                )
            )
            progress.update(1)

    summary = _finalize_summary(
        model_name=get_generator_name(questioner_cfg),
        examples=example_results,
        min_consensus_count=args.min_consensus_count,
        k_candidates=args.k_candidates,
    )
    if official_math_result is not None:
        summary["official_qwen_eval"] = official_math_result
    return summary, example_results


def _run_prompt_batch_evaluation(
    *,
    label: str,
    model_cfg: Dict,
    args: argparse.Namespace,
    examples: List[Dict],
    prompt_builder,
    display_turns: int,
    prebuilt_model=None,
) -> Tuple[Dict, List[Dict]]:
    if prebuilt_model is None:
        logging.info("Loading %s model: %s", label, get_generator_name(model_cfg))
        model = build_generator(model_cfg)
        owns_model = True
    else:
        logging.info("Using preloaded %s model: %s", label, get_generator_name(model_cfg))
        model = prebuilt_model
        owns_model = False

    try:
        prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
        total_candidates = len(examples) * args.k_candidates
        candidates_by_example = []
        pending = []

        with tqdm(total=total_candidates, desc=f"Eval {label}", unit="cand", colour="cyan") as progress:
            for example in examples:
                progress.set_postfix(example=example["example_idx"], turns=display_turns)
                candidates = []
                for candidate_id in range(args.k_candidates):
                    candidate = {
                        "candidate_id": candidate_id,
                        "turns": [],
                        "final_solution": "",
                        "predicted_answer": None,
                        "is_correct": False,
                    }
                    candidates.append(candidate)
                    pending.append(
                        {
                            "candidate": candidate,
                            "prompt": prompt_builder(example, args),
                        }
                    )
                    if len(pending) >= args.generation_batch_size:
                        prompts = [item["prompt"] for item in pending]
                        outputs = model.generate_batch(
                            prompts,
                            max_new_tokens=args.final_max_new_tokens,
                            temperature=args.final_temperature,
                            top_p=args.final_top_p,
                            repetition_penalty=args.final_repetition_penalty,
                            no_repeat_ngram_size=args.final_no_repeat_ngram_size,
                            seed=args.seed,
                        )
                        for item, output in zip(pending, outputs):
                            item["candidate"]["final_solution"] = output.strip()
                        pending.clear()
                    progress.update(1)
                candidates_by_example.append((example, candidates))

            if pending:
                prompts = [item["prompt"] for item in pending]
                outputs = model.generate_batch(
                    prompts,
                    max_new_tokens=args.final_max_new_tokens,
                    temperature=args.final_temperature,
                    top_p=args.final_top_p,
                    repetition_penalty=args.final_repetition_penalty,
                    no_repeat_ngram_size=args.final_no_repeat_ngram_size,
                    seed=args.seed,
                )
                for item, output in zip(pending, outputs):
                    item["candidate"]["final_solution"] = output.strip()
                pending.clear()

        prompt_candidates_by_example = {
            example["example_idx"]: candidates
            for example, candidates in candidates_by_example
        }
        for example, candidates in candidates_by_example:
            for candidate in candidates:
                candidate["predicted_answer"] = extract_final_answer(
                    candidate["final_solution"],
                    dataset_type=prompt_dataset_type,
                )
                candidate["is_correct"] = _score_answer_without_duplicate_math_eval(
                    candidate["predicted_answer"],
                    example["gold_final_answer"],
                    dataset_type=prompt_dataset_type,
                )
        if prompt_dataset_type == "math" and owns_model:
            del model
            model = None
            owns_model = False
            _clear_memory()
        official_math_result = _apply_official_math_candidate_scores(
            examples=examples,
            candidates_by_example=prompt_candidates_by_example,
            dataset_type=prompt_dataset_type,
            prompt_type=args.official_qwen_prompt_type,
        )
        example_results = []
        with tqdm(total=len(candidates_by_example), desc=f"Score {label}", unit="ex", colour="green") as progress:
            for example, candidates in candidates_by_example:
                progress.set_postfix(example=example["example_idx"])
                consensus = _answer_consensus_vote(candidates, args.min_consensus_count)
                example_results.append(
                    _summarize_example(
                        example,
                        candidates,
                        consensus,
                        include_all_candidates=args.include_all_candidates,
                        dataset_type=prompt_dataset_type,
                    )
                )
                progress.update(1)

        summary = _finalize_summary(
            model_name=get_generator_name(model_cfg),
            examples=example_results,
            min_consensus_count=args.min_consensus_count,
            k_candidates=args.k_candidates,
        )
        if official_math_result is not None:
            summary["official_qwen_eval"] = official_math_result
        return summary, example_results
    finally:
        if owns_model and model is not None:
            del model
            _clear_memory()


def _clear_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        from vllm.model_executor.parallel_utils.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass


def _build_comparison_examples(
    candidate_examples: Optional[List[Dict]],
    baseline_examples: Optional[List[Dict]] = None,
    direct_examples: Optional[List[Dict]] = None,
    cot_examples: Optional[List[Dict]] = None,
) -> List[Dict]:
    candidate_by_idx = {example["example_idx"]: example for example in (candidate_examples or [])}
    baseline_by_idx = {example["example_idx"]: example for example in (baseline_examples or [])}
    direct_by_idx = {example["example_idx"]: example for example in (direct_examples or [])}
    cot_by_idx = {example["example_idx"]: example for example in (cot_examples or [])}
    reference_examples = (
        candidate_examples
        or baseline_examples
        or direct_examples
        or cot_examples
        or []
    )
    comparison = []
    for reference in reference_examples:
        example_idx = reference["example_idx"]
        candidate = candidate_by_idx.get(example_idx)
        baseline = baseline_by_idx.get(example_idx)
        direct = direct_by_idx.get(example_idx)
        cot = cot_by_idx.get(example_idx)
        comparison.append(
            {
                "example_idx": example_idx,
                "question": reference["question"],
                "gold_final_answer": reference["gold_final_answer"],
                "questioner": candidate,
                "baseline": baseline,
                "direct_baseline": direct,
                "cot_baseline": cot,
                "improved": bool(
                    candidate
                    and baseline
                    and candidate["representative_is_correct"]
                    and not baseline["representative_is_correct"]
                ),
                "regressed": bool(
                    candidate
                    and baseline
                    and baseline["representative_is_correct"]
                    and not candidate["representative_is_correct"]
                ),
                "improved_vs_direct_baseline": bool(
                    candidate
                    and direct
                    and candidate["representative_is_correct"]
                    and not direct["representative_is_correct"]
                ),
                "regressed_vs_direct_baseline": bool(
                    candidate
                    and direct
                    and direct["representative_is_correct"]
                    and not candidate["representative_is_correct"]
                ),
                "improved_vs_cot_baseline": bool(
                    candidate
                    and cot
                    and candidate["representative_is_correct"]
                    and not cot["representative_is_correct"]
                ),
                "regressed_vs_cot_baseline": bool(
                    candidate
                    and cot
                    and cot["representative_is_correct"]
                    and not candidate["representative_is_correct"]
                ),
            }
        )
    return comparison


def _build_delta(candidate_summary: Dict, baseline_summary: Dict) -> Dict:
    delta = {}
    for key in (
        "retained_rate",
        "consensus_accuracy_all",
        "retained_accuracy",
        "representative_accuracy_all",
        "oracle_any_correct_rate",
        "invalid_answer_example_rate",
        "mean_consensus_count",
    ):
        delta[key] = candidate_summary.get(key, 0.0) - baseline_summary.get(key, 0.0)
    delta["retained_examples"] = candidate_summary.get("retained_examples", 0) - baseline_summary.get(
        "retained_examples", 0
    )
    delta["consensus_correct_examples"] = candidate_summary.get(
        "consensus_correct_examples", 0
    ) - baseline_summary.get("consensus_correct_examples", 0)
    return delta


def _normalized_model_config(config: Dict) -> Dict:
    return {key: value for key, value in config.items() if key not in {"name", "seed"}}


def _build_official_qwen_eval_samples(
    *,
    source_examples: List[Dict],
    result_examples: Optional[List[Dict]],
) -> List[Dict]:
    if not result_examples:
        return []

    source_by_idx = {example["example_idx"]: example for example in source_examples}
    samples = []
    for result in result_examples:
        candidate = result.get("representative_candidate") or {}
        source = source_by_idx.get(result["example_idx"], {})
        final_solution = candidate.get("final_solution", "")
        sample = {
            "idx": result["example_idx"],
            "question": result["question"],
            "pred": [official_extract_answer(final_solution, result.get("dataset_type") or source.get("dataset_type"))],
        }
        if source.get("answer"):
            sample["solution"] = source["answer"]
            if (source.get("dataset_type") or result.get("dataset_type")) in {"college_math", "gsm8k"}:
                sample["answer"] = source["answer"]
        else:
            sample["gt_cot"] = f"\\boxed{{{result.get('gold_final_answer', '')}}}"
            sample["gt"] = result.get("gold_final_answer", "")
        if source.get("answer_index") is not None:
            sample["answer"] = source["answer_index"]
        if source.get("choices") is not None:
            sample["choices"] = source["choices"]
        source_dataset_type = source.get("dataset_type") or result.get("dataset_type")
        if source_dataset_type in {"aime", "aimo_aime", "aime2025", "amc", "aimo_amc"}:
            sample["answer"] = source.get("gold_final_answer") or result.get("gold_final_answer", "")
        for key in ("level", "type", "subject", "final_answer"):
            if source.get(key) is not None:
                sample[key] = source[key]
        samples.append(sample)
    return samples


def _run_official_qwen_eval(
    *,
    source_examples: List[Dict],
    result_examples: Optional[List[Dict]],
    dataset_type: str,
    prompt_type: str,
) -> Optional[Dict]:
    samples = _build_official_qwen_eval_samples(
        source_examples=source_examples,
        result_examples=result_examples,
    )
    if not samples:
        return None
    _, result_json = official_evaluate_predictions(
        samples,
        dataset_type,
        prompt_type=prompt_type,
    )
    return result_json


def _build_summary_payload(
    *,
    args: argparse.Namespace,
    questioner_cfg: Optional[Dict],
    baseline_cfg: Optional[Dict],
    direct_baseline_cfg: Optional[Dict],
    cot_baseline_cfg: Optional[Dict],
    solver_cfg: Dict,
    effective_summarizer_cfg: Dict,
    candidate_summary: Optional[Dict],
    baseline_summary: Optional[Dict],
    direct_baseline_summary: Optional[Dict],
    cot_baseline_summary: Optional[Dict],
    official_qwen_eval: Optional[Dict],
    delta: Optional[Dict],
    direct_delta: Optional[Dict],
    cot_delta: Optional[Dict],
) -> Dict:
    return {
        "run_name": args.run_name,
        "split": args.split,
        "dataset_type": args.dataset_type,
        "prompt_dataset_type": args.prompt_dataset_type or args.dataset_type,
        "limit": args.limit,
        "start_idx": args.start_idx,
        "dataset_year": args.dataset_year,
        "dataset_year_min": args.dataset_year_min,
        "dataset_year_max": args.dataset_year_max,
        "dataset_domains": args.dataset_domains,
        "min_turns": args.min_turns,
        "max_turns": args.max_turns,
        "initial_direct": args.initial_direct,
        "initial_attempt_type": "direct" if args.initial_direct else None,
        "initial_direct_prompt_style": args.initial_direct_prompt_style,
        "final_include_initial_direct": args.final_include_initial_direct,
        "use_summarizer": args.use_summarizer,
        "final_repetition_penalty": args.final_repetition_penalty,
        "final_no_repeat_ngram_size": args.final_no_repeat_ngram_size,
        "official_qwen_eval_enabled": bool(args.official_qwen_eval or args.dataset_type == "math"),
        "official_qwen_prompt_type": args.official_qwen_prompt_type,
        "sample_method": args.sample_method,
        "sample_seed": args.sample_seed,
        "run_questioner": args.run_questioner,
        "questioner_model": (
            get_generator_name(questioner_cfg)
            if args.run_questioner and questioner_cfg is not None
            else None
        ),
        "baseline_model": get_generator_name(baseline_cfg) if baseline_cfg else None,
        "direct_baseline_model": (
            get_generator_name(direct_baseline_cfg) if direct_baseline_cfg else None
        ),
        "cot_baseline_model": (
            get_generator_name(cot_baseline_cfg) if cot_baseline_cfg else None
        ),
        "solver_model": get_generator_name(solver_cfg),
        "summarizer_model": (
            get_generator_name(effective_summarizer_cfg) if args.use_summarizer else None
        ),
        "questioner_summary": candidate_summary,
        "baseline_summary": baseline_summary,
        "direct_baseline_summary": direct_baseline_summary,
        "cot_baseline_summary": cot_baseline_summary,
        "official_qwen_eval": official_qwen_eval or {},
        "delta_vs_baseline": delta,
        "delta_vs_direct_baseline": direct_delta,
        "delta_vs_cot_baseline": cot_delta,
    }


def _write_summary(path: Path, payload: Dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    examples = load_examples(
        dataset_type=args.dataset_type,
        split=args.split,
        limit=args.limit,
        start_idx=args.start_idx,
        data_path=args.data_path,
        dataset_year=args.dataset_year,
        dataset_year_min=args.dataset_year_min,
        dataset_year_max=args.dataset_year_max,
        dataset_domains=args.dataset_domains,
        sample_method=args.sample_method,
        sample_seed=args.sample_seed,
    )
    questioner_cfg = build_model_config(
        args,
        "questioner",
        optional=not args.run_questioner,
    )
    baseline_cfg = build_model_config(args, "baseline", optional=True)
    direct_baseline_cfg = build_model_config(args, "direct_baseline", optional=True)
    cot_baseline_cfg = build_model_config(args, "cot_baseline", optional=True)
    solver_cfg = build_model_config(args, "solver")
    summarizer_cfg = build_model_config(args, "summarizer", optional=True)
    effective_summarizer_cfg = summarizer_cfg or solver_cfg

    output_dir = ensure_dir(EVAL_DIR / args.run_name)
    output_path = Path(args.output_path) if args.output_path else output_dir / f"{args.split}.jsonl"
    summary_path = (
        Path(args.summary_path) if args.summary_path else output_dir / f"{args.split}_summary.json"
    )
    ensure_dir(output_path.parent)
    ensure_dir(summary_path.parent)

    needs_dialogue_models = args.run_questioner or baseline_cfg is not None
    if not needs_dialogue_models:
        logging.info("Skipping questioner/dialogue models; only direct-style baselines are configured.")
    else:
        logging.info("Dialogue evaluation will load and release models stage by stage.")
    try:
        candidate_summary = None
        candidate_examples = None
        if args.run_questioner:
            candidate_summary, candidate_examples = _run_staged_dialogue_evaluation(
                label="questioner",
                questioner_cfg=questioner_cfg,
                solver_cfg=solver_cfg,
                summarizer_cfg=effective_summarizer_cfg,
                args=args,
                examples=examples,
            )

        baseline_summary = None
        baseline_examples = None
        delta = None
        if baseline_cfg is not None:
            baseline_summary, baseline_examples = _run_staged_dialogue_evaluation(
                label="baseline",
                questioner_cfg=baseline_cfg,
                solver_cfg=solver_cfg,
                summarizer_cfg=effective_summarizer_cfg,
                args=args,
                examples=examples,
            )
            delta = _build_delta(candidate_summary, baseline_summary) if candidate_summary is not None else None

        direct_baseline_summary = None
        direct_baseline_examples = None
        direct_delta = None
        if direct_baseline_cfg is not None:
            direct_baseline_summary, direct_baseline_examples = _run_prompt_batch_evaluation(
                label="direct-baseline",
                model_cfg=direct_baseline_cfg,
                args=args,
                examples=examples,
                prompt_builder=_build_direct_prompt,
                display_turns=1,
            )
            direct_delta = (
                _build_delta(candidate_summary, direct_baseline_summary)
                if candidate_summary is not None
                else None
            )

        cot_baseline_summary = None
        cot_baseline_examples = None
        cot_delta = None
        if cot_baseline_cfg is not None:
            cot_baseline_summary, cot_baseline_examples = _run_prompt_batch_evaluation(
                label="cot-baseline",
                model_cfg=cot_baseline_cfg,
                args=args,
                examples=examples,
                prompt_builder=_build_cot_prompt,
                display_turns=1,
            )
            cot_delta = (
                _build_delta(candidate_summary, cot_baseline_summary)
                if candidate_summary is not None
                else None
            )

        comparison_examples = (
            _build_comparison_examples(
                candidate_examples,
                baseline_examples=baseline_examples,
                direct_examples=direct_baseline_examples,
                cot_examples=cot_baseline_examples,
            )
            if (
                candidate_examples is not None
                or baseline_examples is not None
                or direct_baseline_examples is not None
                or cot_baseline_examples is not None
            )
            else []
        )

        official_qwen_eval = {}
        write_jsonl(output_path, comparison_examples, append=False)
        summary_payload = _build_summary_payload(
            args=args,
            questioner_cfg=questioner_cfg,
            baseline_cfg=baseline_cfg,
            direct_baseline_cfg=direct_baseline_cfg,
            cot_baseline_cfg=cot_baseline_cfg,
            solver_cfg=solver_cfg,
            effective_summarizer_cfg=effective_summarizer_cfg,
            candidate_summary=candidate_summary,
            baseline_summary=baseline_summary,
            direct_baseline_summary=direct_baseline_summary,
            cot_baseline_summary=cot_baseline_summary,
            official_qwen_eval=official_qwen_eval,
            delta=delta,
            direct_delta=direct_delta,
            cot_delta=cot_delta,
        )
        _write_summary(summary_path, summary_payload)
        logging.info("Wrote evaluation examples to %s", output_path)
        logging.info("Wrote preliminary evaluation summary to %s", summary_path)

        if args.dataset_type == "math":
            for result_name, result_summary in (
                ("questioner", candidate_summary),
                ("baseline", baseline_summary),
                ("direct_baseline", direct_baseline_summary),
                ("cot_baseline", cot_baseline_summary),
            ):
                if result_summary and result_summary.get("official_qwen_eval") is not None:
                    official_qwen_eval[result_name] = result_summary["official_qwen_eval"]

        if args.official_qwen_eval and args.dataset_type != "math":
            effective_dataset_type = args.prompt_dataset_type or args.dataset_type
            try:
                if cot_baseline_examples is not None:
                    official_qwen_eval["cot_baseline"] = _run_official_qwen_eval(
                        source_examples=examples,
                        result_examples=cot_baseline_examples,
                        dataset_type=effective_dataset_type,
                        prompt_type=args.official_qwen_prompt_type,
                    )
                if direct_baseline_examples is not None:
                    official_qwen_eval["direct_baseline"] = _run_official_qwen_eval(
                        source_examples=examples,
                        result_examples=direct_baseline_examples,
                        dataset_type=effective_dataset_type,
                        prompt_type=args.official_qwen_prompt_type,
                    )
                if candidate_examples is not None:
                    official_qwen_eval["questioner"] = _run_official_qwen_eval(
                        source_examples=examples,
                        result_examples=candidate_examples,
                        dataset_type=effective_dataset_type,
                        prompt_type=args.official_qwen_prompt_type,
                    )
            except Exception as exc:
                logging.exception("Official Qwen evaluation failed; keeping primary evaluation outputs.")
                official_qwen_eval["error"] = repr(exc)

        if official_qwen_eval:
            summary_payload["official_qwen_eval"] = official_qwen_eval
            _write_summary(summary_path, summary_payload)
            logging.info("Updated evaluation summary with official Qwen scores at %s", summary_path)
    finally:
        _clear_memory()

    logging.info("Wrote evaluation examples to %s", output_path)
    logging.info("Wrote evaluation summary to %s", summary_path)


if __name__ == "__main__":
    main()
