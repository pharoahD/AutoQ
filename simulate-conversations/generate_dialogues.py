import argparse
import gc
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "autoq").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate repo root for autoq imports.")


_bootstrap_repo_root()

from autoq.conversation import (
    clean_dialogue_summary,
    clean_question,
    clean_solver_reply,
    render_dialogue_context,
    render_final_solver_context,
)
from autoq.cli_config import add_config_arg, parse_args_with_config
from autoq.data import answers_match, extract_final_answer, load_examples, write_jsonl
from autoq.inference import build_generator, get_generator_name
from autoq.paths import SIMULATION_DIR, ensure_dir
from autoq.progress import tqdm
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


def add_model_args(parser: argparse.ArgumentParser, prefix: str, default_name: str) -> None:
    parser.add_argument(f"--{prefix}-backend", default="openai_compatible")
    parser.add_argument(f"--{prefix}-name", default=default_name)
    parser.add_argument(f"--{prefix}-model", default="")
    parser.add_argument(f"--{prefix}-api-key", default=None)
    parser.add_argument(f"--{prefix}-base-url", default=None)
    parser.add_argument(f"--{prefix}-request-timeout", type=int, default=120)
    parser.add_argument(f"--{prefix}-cache-dir", default=None)
    parser.add_argument(f"--{prefix}-device-map", default="auto")
    parser.add_argument(f"--{prefix}-torch-dtype", default="float16")
    parser.add_argument(f"--{prefix}-load-in-8bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(f"--{prefix}-tensor-parallel-size", type=int, default=1)
    parser.add_argument(f"--{prefix}-pipeline-parallel-size", type=int, default=1)
    parser.add_argument(f"--{prefix}-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(f"--{prefix}-trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(f"--{prefix}-enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(f"--{prefix}-apply-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(f"--{prefix}-seed", type=int, default=1)


def build_model_config(args: argparse.Namespace, prefix: str, *, optional: bool = False) -> Dict | None:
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
    parser = argparse.ArgumentParser(description="Generate zero-shot multi-turn math dialogues.")
    add_config_arg(parser)
    parser.add_argument("--run-name", default="autoq-default")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--dataset-type",
        choices=["gsm8k", "deepscaler", "math", "mmlu_stem", "aimo_amc", "aimo_aime", "aime", "omni_math"],
        default="gsm8k",
    )
    parser.add_argument(
        "--prompt-dataset-type",
        choices=["gsm8k", "deepscaler", "math", "mmlu_stem", "aimo_amc", "aimo_aime", "aime", "omni_math"],
        default=None,
        help="Dataset prompt style to use. Defaults to --dataset-type while keeping data loading unchanged.",
    )
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--dataset-year", type=int, default=None)
    parser.add_argument("--dataset-year-min", type=int, default=None)
    parser.add_argument("--dataset-year-max", type=int, default=None)
    parser.add_argument("--dataset-domains", default=None)
    parser.add_argument("--sample-method", choices=["slice", "random"], default="slice")
    parser.add_argument("--sample-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--k-candidates", type=int, default=4)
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

    parser.add_argument("--questioner-max-new-tokens", type=int, default=96)
    parser.add_argument("--questioner-temperature", type=float, default=0.9)
    parser.add_argument("--questioner-top-p", type=float, default=0.95)
    parser.add_argument("--solver-max-new-tokens", type=int, default=160)
    parser.add_argument("--solver-temperature", type=float, default=0.2)
    parser.add_argument("--solver-top-p", type=float, default=0.95)
    parser.add_argument("--summary-max-new-tokens", type=int, default=128)
    parser.add_argument("--summary-temperature", type=float, default=0.0)
    parser.add_argument("--summary-top-p", type=float, default=1.0)
    parser.add_argument("--final-max-new-tokens", type=int, default=512)
    parser.add_argument("--final-temperature", type=float, default=0.0)
    parser.add_argument("--final-top-p", type=float, default=1.0)
    parser.add_argument("--final-repetition-penalty", type=float, default=None)
    parser.add_argument("--final-no-repeat-ngram-size", type=int, default=0)

    add_model_args(parser, "questioner", "questioner")
    add_model_args(parser, "solver", "solver")
    add_model_args(parser, "summarizer", "summary-solver")
    return parse_args_with_config(parser, section="generate")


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


def _batch_generate(
    generator,
    prompts: List[Tuple[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None = None,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
) -> List[str]:
    if not prompts:
        return []
    if hasattr(generator, "generate_batch"):
        return generator.generate_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
    return [
        generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        for system_prompt, user_prompt in prompts
    ]


def _candidate_turn_count(example: Dict, candidate_id: int, args: argparse.Namespace) -> int:
    min_turns = args.max_turns if args.min_turns is None else args.min_turns
    if min_turns > args.max_turns:
        raise ValueError("--min-turns cannot be greater than --max-turns")
    return random.Random(
        args.seed + (example["example_idx"] * 1000) + (candidate_id * 100) + 17
    ).randint(min_turns, args.max_turns)


def _new_candidate_state(example: Dict, candidate_id: int, args: argparse.Namespace, prompt_dataset_type: str) -> Dict[str, Any]:
    return {
        "example": example,
        "candidate_id": candidate_id,
        "prompt_dataset_type": prompt_dataset_type,
        "candidate_turns": _candidate_turn_count(example, candidate_id, args),
        "turns": [],
        "initial_direct_solution": "",
        "initial_direct_predicted_answer": None,
        "dialogue_summary": "",
        "final_solution": "",
        "predicted_answer": None,
    }


def _finalize_candidate(state: Dict[str, Any], args: argparse.Namespace) -> Dict:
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
        "is_correct": answers_match(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }
    if args.initial_direct:
        initial_direct_predicted_answer = state["initial_direct_predicted_answer"]
        candidate.update(
            {
                "initial_direct_solution": state["initial_direct_solution"],
                "initial_direct_predicted_answer": initial_direct_predicted_answer,
                "initial_direct_is_correct": answers_match(
                    initial_direct_predicted_answer,
                    example["gold_final_answer"],
                    dataset_type=prompt_dataset_type,
                ),
            }
        )
    return candidate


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
    )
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
        "is_correct": answers_match(
            predicted_answer,
            example["gold_final_answer"],
            dataset_type=prompt_dataset_type,
        ),
    }
    if args.initial_direct:
        candidate.update(
            {
                "initial_direct_solution": initial_direct_solution,
                "initial_direct_predicted_answer": initial_direct_predicted_answer,
                "initial_direct_is_correct": answers_match(
                    initial_direct_predicted_answer,
                    example["gold_final_answer"],
                    dataset_type=prompt_dataset_type,
                ),
            }
        )
    return candidate


def _normalized_model_config(config: Dict) -> Dict:
    return {key: value for key, value in config.items() if key not in {"name", "seed"}}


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


def _load_stage_generator(model_cfg: Dict, label: str):
    logging.info("Loading %s model: %s", label, get_generator_name(model_cfg))
    return build_generator(model_cfg)


def _generate_candidates_batched(
    examples: List[Dict],
    args: argparse.Namespace,
    questioner_cfg: Dict,
    solver_cfg: Dict,
    effective_summarizer_cfg: Dict,
    progress,
) -> Dict[int, List[Dict]]:
    prompt_dataset_type = args.prompt_dataset_type or args.dataset_type
    states_by_example: Dict[int, List[Dict[str, Any]]] = {example["example_idx"]: [] for example in examples}
    states: List[Dict[str, Any]] = []
    for example in examples:
        for candidate_id in range(args.k_candidates):
            state = _new_candidate_state(example, candidate_id, args, prompt_dataset_type)
            states.append(state)
            states_by_example[example["example_idx"]].append(state)

    if args.initial_direct:
        logging.info("Generating initial direct solver attempts in one batch: %s candidates", len(states))
        prompts = [
            _render_initial_direct_prompt(
                question=state["example"]["question"],
                prompt_dataset_type=state["prompt_dataset_type"],
                args=args,
            )
            for state in states
        ]
        solver = _load_stage_generator(solver_cfg, "initial-direct solver")
        try:
            outputs = _batch_generate(
                solver,
                prompts,
                max_new_tokens=args.final_max_new_tokens,
                temperature=args.final_temperature,
                top_p=args.final_top_p,
                seed=args.seed + 7,
                repetition_penalty=args.final_repetition_penalty,
                no_repeat_ngram_size=args.final_no_repeat_ngram_size,
            )
        finally:
            del solver
            _clear_memory()
        for state, output in zip(states, outputs):
            initial_direct_solution = output.strip()
            state["initial_direct_solution"] = initial_direct_solution
            state["initial_direct_predicted_answer"] = extract_final_answer(
                initial_direct_solution,
                dataset_type=state["prompt_dataset_type"],
            )

    for turn_index in range(1, args.max_turns + 1):
        active_states = [state for state in states if state["candidate_turns"] >= turn_index]
        if not active_states:
            continue

        logging.info(
            "Generating dialogue turn %s/%s in batches: %s active candidates",
            turn_index,
            args.max_turns,
            len(active_states),
        )
        question_prompts = []
        transcripts = []
        for state in active_states:
            transcript = render_dialogue_context(
                state["turns"],
                initial_direct_solution=state["initial_direct_solution"],
                initial_direct_answer=state["initial_direct_predicted_answer"],
            )
            transcripts.append(transcript)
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
        questioner = _load_stage_generator(questioner_cfg, f"questioner turn {turn_index}")
        try:
            questions = _batch_generate(
                questioner,
                question_prompts,
                max_new_tokens=args.questioner_max_new_tokens,
                temperature=args.questioner_temperature,
                top_p=args.questioner_top_p,
                seed=args.seed + turn_index,
            )
        finally:
            del questioner
            _clear_memory()
        cleaned_questions = [clean_question(question) for question in questions]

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
        solver = _load_stage_generator(solver_cfg, f"solver turn {turn_index}")
        try:
            solver_outputs = _batch_generate(
                solver,
                solver_prompts,
                max_new_tokens=args.solver_max_new_tokens,
                temperature=args.solver_temperature,
                top_p=args.solver_top_p,
                seed=args.seed + turn_index,
            )
        finally:
            del solver
            _clear_memory()
        for state, latest_question, solver_output in zip(active_states, cleaned_questions, solver_outputs):
            state["turns"].append(
                {
                    "turn_index": turn_index,
                    "question": latest_question,
                    "answer": clean_solver_reply(solver_output),
                }
            )

    logging.info("Generating dialogue summaries in one batch: %s candidates", len(states))
    summary_prompts = []
    final_transcripts = []
    for state in states:
        final_transcript = render_dialogue_context(
            state["turns"],
            initial_direct_solution=state["initial_direct_solution"],
            initial_direct_answer=state["initial_direct_predicted_answer"],
        )
        final_transcripts.append(final_transcript)
        summary_prompts.append(
            (
                get_final_summary_system_prompt(state["prompt_dataset_type"]),
                render_final_summary_user_prompt(
                    question=state["example"]["question"],
                    transcript=final_transcript,
                    dataset_type=state["prompt_dataset_type"],
                ),
            )
        )
    summarizer = _load_stage_generator(effective_summarizer_cfg, "summary")
    try:
        summaries = _batch_generate(
            summarizer,
            summary_prompts,
            max_new_tokens=args.summary_max_new_tokens,
            temperature=args.summary_temperature,
            top_p=args.summary_top_p,
            seed=args.seed + 98,
        )
    finally:
        del summarizer
        _clear_memory()
    for state, summary in zip(states, summaries):
        state["dialogue_summary"] = clean_dialogue_summary(summary)

    logging.info("Generating final solver answers in one batch: %s candidates", len(states))
    final_prompts = []
    for state, final_transcript in zip(states, final_transcripts):
        final_history = render_final_solver_context(
            dialogue_summary=state["dialogue_summary"],
            final_transcript=final_transcript,
            initial_direct_solution=state["initial_direct_solution"],
            initial_direct_answer=state["initial_direct_predicted_answer"],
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
    solver = _load_stage_generator(solver_cfg, "final solver")
    try:
        final_solutions = _batch_generate(
            solver,
            final_prompts,
            max_new_tokens=args.final_max_new_tokens,
            temperature=args.final_temperature,
            top_p=args.final_top_p,
            seed=args.seed + 99,
            repetition_penalty=args.final_repetition_penalty,
            no_repeat_ngram_size=args.final_no_repeat_ngram_size,
        )
    finally:
        del solver
        _clear_memory()
    for state, final_solution in zip(states, final_solutions):
        state["final_solution"] = final_solution.strip()
        state["predicted_answer"] = extract_final_answer(
            state["final_solution"],
            dataset_type=state["prompt_dataset_type"],
        )
        progress.update(1)

    return {
        example_idx: [_finalize_candidate(state, args) for state in example_states]
        for example_idx, example_states in states_by_example.items()
    }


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
    questioner_cfg = build_model_config(args, "questioner")
    solver_cfg = build_model_config(args, "solver")
    summarizer_cfg = build_model_config(args, "summarizer", optional=True)
    effective_summarizer_cfg = summarizer_cfg or solver_cfg
    if summarizer_cfg is None:
        logging.info("Using solver model for dialogue summaries: %s", get_generator_name(solver_cfg))
    elif _normalized_model_config(summarizer_cfg) == _normalized_model_config(solver_cfg):
        logging.info(
            "Reusing solver model for dialogue summaries: %s",
            get_generator_name(summarizer_cfg),
        )
    elif _normalized_model_config(summarizer_cfg) == _normalized_model_config(questioner_cfg):
        logging.info(
            "Reusing questioner model for dialogue summaries: %s",
            get_generator_name(summarizer_cfg),
        )
    else:
        logging.info("Using separate summarizer model: %s", get_generator_name(summarizer_cfg))

    output_dir = ensure_dir(SIMULATION_DIR / args.run_name)
    output_path = output_dir / f"{args.split}.jsonl"
    logging.info("Writing %s simulations to %s", args.dataset_type, output_path)

    records = []
    total_candidates = len(examples) * args.k_candidates
    with tqdm(total=total_candidates, desc=f"Generate {args.dataset_type}", unit="cand", colour="green") as progress:
        candidates_by_example = _generate_candidates_batched(
            examples,
            args,
            questioner_cfg,
            solver_cfg,
            effective_summarizer_cfg,
            progress,
        )
        for example in examples:
            progress.set_postfix(
                example=example["example_idx"],
                turns=args.max_turns,
            )
            records.append(
                {
                    "run_name": args.run_name,
                    "split": args.split,
                    "dataset_type": example.get("dataset_type", args.dataset_type),
                    "prompt_dataset_type": args.prompt_dataset_type or args.dataset_type,
                    "example_idx": example["example_idx"],
                    "question": example["question"],
                    "gold_solution": example["answer"],
                    "gold_final_answer": example["gold_final_answer"],
                    "questioner_model": get_generator_name(questioner_cfg),
                    "solver_model": get_generator_name(solver_cfg),
                    "summarizer_model": get_generator_name(effective_summarizer_cfg),
                    "generation_config": {
                        "k_candidates": args.k_candidates,
                        "max_turns": args.max_turns,
                        "min_turns": args.min_turns,
                        "initial_direct": args.initial_direct,
                        "initial_direct_prompt_style": args.initial_direct_prompt_style,
                        "final_include_initial_direct": args.final_include_initial_direct,
                        "seed": args.seed,
                        "prompt_dataset_type": args.prompt_dataset_type or args.dataset_type,
                        "dataset_year": args.dataset_year,
                        "dataset_year_min": args.dataset_year_min,
                        "dataset_year_max": args.dataset_year_max,
                        "dataset_domains": args.dataset_domains,
                        "sample_method": args.sample_method,
                        "sample_seed": args.sample_seed,
                    },
                    "candidates": candidates_by_example[example["example_idx"]],
                }
            )

    write_jsonl(output_path, records, append=False)
    logging.info("Finished writing %s records.", len(records))


if __name__ == "__main__":
    main()
