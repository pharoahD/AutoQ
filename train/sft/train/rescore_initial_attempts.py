import argparse
import json
import shutil
import sys
from pathlib import Path


def _bootstrap_repo_root() -> None:
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "autoq").exists():
            sys.path.insert(0, str(parent))
            return
    raise RuntimeError("Could not locate repository root.")


_bootstrap_repo_root()

from autoq.data import answers_match, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-score saved initial attempts with the project's answers_match()."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--dataset-type", default=None)
    parser.add_argument("--backup", action="store_true")
    return parser.parse_args()


def _saved_candidates(questioner: dict) -> list[dict]:
    candidates = questioner.get("candidates") or []
    if candidates:
        return candidates
    representative = questioner.get("representative_candidate")
    return [representative] if representative else []


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    summary_path = Path(args.summary_path) if args.summary_path else input_path.with_name(
        f"{input_path.stem}_summary.json"
    )
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    dataset_type = args.dataset_type or summary.get("prompt_dataset_type") or summary.get(
        "dataset_type"
    )
    if not dataset_type:
        raise ValueError("Dataset type is unavailable; pass --dataset-type explicitly.")

    rows = read_jsonl(input_path)
    old_correct = 0
    new_correct = 0
    candidate_count = 0
    changed = 0
    scored_examples = 0
    correct_examples = 0

    for row in rows:
        questioner = row.get("questioner") or row
        candidates = _saved_candidates(questioner)
        initial_candidates = [
            candidate
            for candidate in candidates
            if candidate.get("initial_direct_predicted_answer") is not None
        ]
        for candidate in initial_candidates:
            old_score = bool(candidate.get("initial_direct_is_correct"))
            new_score = answers_match(
                candidate["initial_direct_predicted_answer"],
                row["gold_final_answer"],
                dataset_type=dataset_type,
            )
            old_correct += int(old_score)
            new_correct += int(new_score)
            changed += int(old_score != new_score)
            candidate_count += 1
            candidate["initial_direct_is_correct"] = bool(new_score)
            candidate["initial_attempt_judge_method"] = "hybrid"

        if initial_candidates:
            representative = questioner.get("representative_candidate") or initial_candidates[0]
            example_correct = bool(representative.get("initial_direct_is_correct"))
            scored_examples += 1
            correct_examples += int(example_correct)
            questioner["initial_attempt_judge_method"] = "hybrid"
            questioner["initial_attempt_correct_count"] = sum(
                bool(candidate["initial_direct_is_correct"]) for candidate in initial_candidates
            )
            questioner["initial_attempt_candidate_count"] = len(initial_candidates)
            questioner["initial_attempt_accuracy"] = (
                questioner["initial_attempt_correct_count"] / len(initial_candidates)
            )
            questioner["representative_initial_attempt_is_correct"] = example_correct

    if args.backup:
        shutil.copy2(input_path, input_path.with_suffix(input_path.suffix + ".bak"))
        if summary_path.exists():
            shutil.copy2(summary_path, summary_path.with_suffix(summary_path.suffix + ".bak"))

    write_jsonl(input_path, rows, append=False)
    summary["initial_attempt_judge_method"] = "hybrid"
    questioner_summary = summary.setdefault("questioner_summary", {})
    questioner_summary.update(
        {
            "initial_attempt_scored_examples": scored_examples,
            "initial_attempt_correct_examples": correct_examples,
            "initial_attempt_accuracy_all": correct_examples / scored_examples if scored_examples else 0.0,
            "initial_attempt_candidate_correct_count": new_correct,
            "initial_attempt_total_candidate_count": candidate_count,
            "initial_attempt_candidate_accuracy_all": new_correct / candidate_count if candidate_count else 0.0,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset_type": dataset_type,
                "scored_examples": scored_examples,
                "candidate_count": candidate_count,
                "old_correct": old_correct,
                "new_correct": new_correct,
                "changed": changed,
                "accuracy": new_correct / candidate_count if candidate_count else 0.0,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
