import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "autoq").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate repo root for autoq imports.")


_bootstrap_repo_root()

from autoq.data import load_examples, read_jsonl, write_jsonl
from autoq.paths import EVAL_DIR
from autoq.qwen_math_eval import official_evaluate_predictions, official_extract_answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-score existing evaluation outputs with Qwen official evaluate.py.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-type", default="math")
    parser.add_argument("--prompt-dataset-type", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--dataset-year", type=int, default=None)
    parser.add_argument("--sample-method", choices=["slice", "random"], default="slice")
    parser.add_argument("--sample-seed", type=int, default=1)
    parser.add_argument("--input-path", default=None)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument(
        "--target",
        choices=["baseline", "cot_baseline", "direct_baseline", "questioner", "initial_direct"],
        default="cot_baseline",
    )
    parser.add_argument("--official-qwen-prompt-type", default="qwen25-math-cot")
    parser.add_argument(
        "--write-results",
        action="store_true",
        help="Also update the target correctness fields in the input jsonl.",
    )
    parser.add_argument(
        "--score-all-candidates",
        action="store_true",
        help="When saved candidates are present, official-score every candidate instead of only representative_candidate.",
    )
    return parser.parse_args()


def _get_target_result(result: Dict, target: str) -> Optional[Dict]:
    if target == "initial_direct":
        return result.get("questioner") or result
    if result.get(target):
        return result[target]
    if target == "questioner" and result.get("representative_candidate"):
        return result
    return None


def _build_official_samples(
    *,
    source_examples: List[Dict],
    result_examples: List[Dict],
    target: str,
    dataset_type: str,
    score_all_candidates: bool = False,
) -> List[Dict]:
    source_by_idx = {example["example_idx"]: example for example in source_examples}
    samples = []
    for result in result_examples:
        target_result = _get_target_result(result, target)
        if not target_result:
            continue
        source = source_by_idx.get(result["example_idx"], {})
        candidates = target_result.get("candidates") or []
        if not score_all_candidates or not candidates:
            candidates = [target_result.get("representative_candidate") or {}]
        for candidate in candidates:
            candidate_id = candidate.get("candidate_id", 0)
            final_solution = (
                candidate.get("initial_direct_solution", "")
                if target == "initial_direct"
                else candidate.get("final_solution", "")
            )
            sample = {
                "idx": f"{result['example_idx']}:{candidate_id}" if score_all_candidates else result["example_idx"],
                "example_idx": result["example_idx"],
                "candidate_id": candidate_id,
                "question": result["question"],
                "pred": [official_extract_answer(final_solution, dataset_type)],
            }
            if source.get("answer"):
                sample["solution"] = source["answer"]
                if dataset_type in {"college_math", "gsm8k"}:
                    sample["answer"] = source["answer"]
            else:
                sample["gt_cot"] = f"\\boxed{{{result.get('gold_final_answer', '')}}}"
                sample["gt"] = result.get("gold_final_answer", "")
            if source.get("answer_index") is not None:
                sample["answer"] = source["answer_index"]
            if source.get("choices") is not None:
                sample["choices"] = source["choices"]
            if dataset_type in {"aime", "aimo_aime", "aime2025", "amc", "aimo_amc"}:
                sample["answer"] = source.get("gold_final_answer") or result.get("gold_final_answer", "")
            for key in ("level", "type", "subject", "final_answer"):
                if source.get(key) is not None:
                    sample[key] = source[key]
            samples.append(sample)
    return samples


def _finalize_target_summary(
    *,
    model_name: str,
    examples: List[Dict],
    k_candidates: int,
    min_consensus_count: int,
) -> Dict:
    total = len(examples)
    retained = sum(bool(example.get("retained")) for example in examples)
    consensus_correct = sum(bool(example.get("consensus_is_correct")) for example in examples)
    representative_correct = sum(bool(example.get("representative_is_correct")) for example in examples)
    any_correct = sum(bool(example.get("any_candidate_correct")) for example in examples)
    invalid_examples = sum((example.get("invalid_answer_count") or 0) > 0 for example in examples)
    consensus_total = sum(int(example.get("consensus_count") or 0) for example in examples)
    total_candidate_count = sum(sum((example.get("answer_counts") or {}).values()) for example in examples)
    correct_candidate_count = sum(int(example.get("correct_candidate_count") or 0) for example in examples)
    return {
        "model_name": model_name,
        "num_examples": total,
        "k_candidates": k_candidates,
        "min_consensus_count": min_consensus_count,
        "retained_examples": retained,
        "retained_rate": retained / total if total else 0.0,
        "consensus_correct_examples": consensus_correct,
        "consensus_accuracy_all": consensus_correct / total if total else 0.0,
        "retained_accuracy": consensus_correct / retained if retained else 0.0,
        "representative_accuracy_all": representative_correct / total if total else 0.0,
        "oracle_any_correct_rate": any_correct / total if total else 0.0,
        "candidate_correct_count": correct_candidate_count,
        "total_candidate_count": total_candidate_count,
        "candidate_accuracy_all": correct_candidate_count / total_candidate_count if total_candidate_count else 0.0,
        "invalid_answer_example_rate": invalid_examples / total if total else 0.0,
        "mean_consensus_count": consensus_total / total if total else 0.0,
    }


def _apply_official_scores(
    *,
    result_examples: List[Dict],
    official_samples: List[Dict],
    target: str,
    score_all_candidates: bool = False,
) -> None:
    by_idx = {str(sample["idx"]): sample for sample in official_samples}
    for result in result_examples:
        target_result = _get_target_result(result, target)
        if not target_result:
            continue
        candidates = target_result.get("candidates") or []
        if score_all_candidates and candidates:
            scored_candidates = []
            for candidate in candidates:
                sample = by_idx.get(f"{result['example_idx']}:{candidate.get('candidate_id', 0)}")
                if sample is None:
                    continue
                official_pred = (sample.get("pred") or ["[invalid]"])[0]
                score = bool((sample.get("score") or [False])[0])
                if target == "initial_direct":
                    candidate["initial_direct_predicted_answer"] = official_pred
                    candidate["initial_direct_is_correct"] = score
                else:
                    candidate["predicted_answer"] = official_pred
                    candidate["is_correct"] = score
                scored_candidates.append(candidate)
            if not scored_candidates or target == "initial_direct":
                continue

            grouped: Dict[str, List[Dict]] = {}
            for candidate in scored_candidates:
                grouped.setdefault(candidate.get("predicted_answer"), []).append(candidate)
            ranked_answers = sorted(
                grouped.items(),
                key=lambda item: (len(item[1]), item[0] or ""),
                reverse=True,
            )
            top_answer, top_candidates = ranked_answers[0]
            retained_candidate_ids = [candidate["candidate_id"] for candidate in top_candidates]
            best_candidate_id = min(retained_candidate_ids)
            best_candidate = next(
                candidate for candidate in scored_candidates if candidate["candidate_id"] == best_candidate_id
            )

            target_result["consensus_answer"] = top_answer
            target_result["answer_counts"] = {
                str(answer): len(answer_candidates)
                for answer, answer_candidates in ranked_answers
            }
            target_result["consensus_count"] = len(top_candidates)
            target_result["retained"] = True
            target_result["retained_candidate_ids"] = retained_candidate_ids
            target_result["best_candidate_id"] = best_candidate_id
            target_result["representative_candidate"] = best_candidate
            target_result["representative_is_correct"] = bool(best_candidate.get("is_correct"))
            target_result["consensus_is_correct"] = any(bool(candidate.get("is_correct")) for candidate in top_candidates)
            target_result["any_candidate_correct"] = any(bool(candidate.get("is_correct")) for candidate in scored_candidates)
            target_result["correct_candidate_count"] = sum(bool(candidate.get("is_correct")) for candidate in scored_candidates)
            target_result["candidate_accuracy"] = target_result["correct_candidate_count"] / len(scored_candidates)
            target_result["invalid_answer_count"] = sum(
                candidate.get("predicted_answer") == "[invalid]" for candidate in scored_candidates
            )
            continue

        sample = by_idx.get(str(result["example_idx"]))
        if sample is None:
            continue
        score = bool((sample.get("score") or [False])[0])
        official_pred = (sample.get("pred") or ["[invalid]"])[0]
        candidate = target_result.get("representative_candidate") or {}

        if target == "initial_direct":
            candidate["initial_direct_predicted_answer"] = official_pred
            candidate["initial_direct_is_correct"] = score
            continue

        candidate["predicted_answer"] = official_pred
        candidate["is_correct"] = score
        target_result["consensus_answer"] = official_pred
        target_result["answer_counts"] = {str(official_pred): 1}
        target_result["consensus_count"] = 1
        target_result["retained"] = True
        target_result["retained_candidate_ids"] = [candidate.get("candidate_id", 0)]
        target_result["best_candidate_id"] = candidate.get("candidate_id", 0)
        target_result["representative_is_correct"] = score
        target_result["consensus_is_correct"] = score
        target_result["any_candidate_correct"] = score
        target_result["correct_candidate_count"] = int(score)
        target_result["candidate_accuracy"] = float(score)
        target_result["invalid_answer_count"] = int(official_pred == "[invalid]")


def _update_target_summary(summary: Dict, result_examples: List[Dict], target: str) -> None:
    if target == "initial_direct":
        return
    target_examples = []
    for row in result_examples:
        target_result = _get_target_result(row, target)
        if target_result:
            target_examples.append(target_result)
    summary_key = f"{target}_summary"
    old_summary = summary.get(summary_key) or {}
    model_name = old_summary.get("model_name") or summary.get(f"{target}_model") or target
    k_candidates = int(old_summary.get("k_candidates") or summary.get("k_candidates") or 1)
    min_consensus_count = int(
        old_summary.get("min_consensus_count") or summary.get("min_consensus_count") or 1
    )
    summary[summary_key] = _finalize_target_summary(
        model_name=model_name,
        examples=target_examples,
        k_candidates=k_candidates,
        min_consensus_count=min_consensus_count,
    )


def main() -> None:
    args = parse_args()
    eval_dir = EVAL_DIR / args.run_name
    input_path = Path(args.input_path) if args.input_path else eval_dir / f"{args.split}.jsonl"
    summary_path = Path(args.summary_path) if args.summary_path else eval_dir / f"{args.split}_summary.json"

    result_examples = read_jsonl(input_path)
    source_examples = load_examples(
        dataset_type=args.dataset_type,
        split=args.split,
        limit=args.limit,
        start_idx=args.start_idx,
        data_path=args.data_path,
        dataset_year=args.dataset_year,
        sample_method=args.sample_method,
        sample_seed=args.sample_seed,
    )
    samples = _build_official_samples(
        source_examples=source_examples,
        result_examples=result_examples,
        target=args.target,
        dataset_type=args.prompt_dataset_type or args.dataset_type,
        score_all_candidates=args.score_all_candidates,
    )
    if not samples:
        raise ValueError(
            f"No samples found for target '{args.target}' in {input_path}. "
            f"Check that the jsonl contains a '{args.target}' field."
        )
    official_samples, official_result = official_evaluate_predictions(
        samples,
        args.prompt_dataset_type or args.dataset_type,
        prompt_type=args.official_qwen_prompt_type,
    )

    summary = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    summary.setdefault("official_qwen_eval", {})[args.target] = official_result
    summary["official_qwen_eval_enabled"] = True
    summary["official_qwen_prompt_type"] = args.official_qwen_prompt_type
    if args.write_results:
        _apply_official_scores(
            result_examples=result_examples,
            official_samples=official_samples,
            target=args.target,
            score_all_candidates=args.score_all_candidates,
        )
        _update_target_summary(summary, result_examples, args.target)
        write_jsonl(input_path, result_examples, append=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(official_result, indent=2, ensure_ascii=False))
    print(f"Updated {summary_path}")


if __name__ == "__main__":
    main()
