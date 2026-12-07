import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List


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
from autoq.data import read_jsonl, write_jsonl
from autoq.paths import SIMULATION_DIR, VOTE_DIR, ensure_dir
from autoq.progress import tqdm


logging.basicConfig(level=logging.INFO)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vote for the best math dialogue.")
    add_config_arg(parser)
    parser.add_argument("--run-name", default="autoq-default")
    parser.add_argument("--split", default="train")
    parser.add_argument("--simulation-path", default=None)
    parser.add_argument(
        "--vote-method",
        choices=["answer_consensus", "first_candidate"],
        default="answer_consensus",
        help=(
            "Selection rule. first_candidate is the no-voting ablation: it ignores "
            "candidate answers, retains every problem, and deterministically selects "
            "the candidate with the lowest candidate_id."
        ),
    )
    parser.add_argument("--min-consensus-count", type=int, default=3)
    return parse_args_with_config(parser, section="vote")


def _group_candidates_by_answer(candidates: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for candidate in candidates:
        answer = candidate.get("predicted_answer")
        grouped.setdefault(answer, []).append(candidate)
    return grouped


def _answer_consensus_vote(candidates: List[Dict], min_consensus_count: int) -> Dict:
    grouped = _group_candidates_by_answer(candidates)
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

    return {
        "consensus_answer": top_answer,
        "consensus_count": top_count,
        "retained": retained,
        "retained_candidate_ids": retained_candidate_ids,
        "best_candidate_id": best_candidate_id,
        "representative_strategy": "lowest_candidate_id_among_retained",
        "answer_counts": {
            str(answer): len(answer_candidates)
            for answer, answer_candidates in ranked_answers
        },
    }


def _first_candidate_vote(candidates: List[Dict]) -> Dict:
    """Select one candidate without inspecting answers or gold labels."""
    if not candidates:
        raise ValueError("first_candidate requires at least one candidate")
    best_candidate = min(candidates, key=lambda candidate: candidate["candidate_id"])
    best_candidate_id = best_candidate["candidate_id"]
    return {
        "method": "first_candidate",
        "retained": True,
        "retained_candidate_ids": [best_candidate_id],
        "best_candidate_id": best_candidate_id,
        "representative_strategy": "lowest_candidate_id_without_voting",
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.simulation_path) if args.simulation_path else SIMULATION_DIR / args.run_name / f"{args.split}.jsonl"
    output_dir = ensure_dir(VOTE_DIR / args.run_name)
    output_path = output_dir / f"{args.split}.jsonl"

    records = read_jsonl(input_path)
    processed = []
    with tqdm(records, total=len(records), desc="Vote GSM8K", unit="prob", colour="blue") as progress:
        for record in progress:
            progress.set_postfix(example=record["example_idx"], mode=args.vote_method)
            candidates = record["candidates"]
            enriched = dict(record)

            if args.vote_method == "first_candidate":
                selection = _first_candidate_vote(candidates)
                best_candidate = next(
                    candidate
                    for candidate in candidates
                    if candidate["candidate_id"] == selection["best_candidate_id"]
                )
                enriched["vote"] = selection
                enriched["retained_candidates"] = [best_candidate]
                enriched["best_candidate"] = best_candidate
                processed.append(enriched)
                continue

            if args.vote_method == "answer_consensus":
                consensus = _answer_consensus_vote(candidates, args.min_consensus_count)
                retained_candidates = [
                    candidate
                    for candidate in candidates
                    if candidate["candidate_id"] in set(consensus["retained_candidate_ids"])
                ]
                best_candidate = None
                if consensus["best_candidate_id"] is not None:
                    best_candidate = next(
                        candidate
                        for candidate in candidates
                        if candidate["candidate_id"] == consensus["best_candidate_id"]
                    )

                enriched["vote"] = {
                    "method": args.vote_method,
                    "min_consensus_count": args.min_consensus_count,
                    "consensus_answer": consensus["consensus_answer"],
                    "consensus_count": consensus["consensus_count"],
                    "answer_counts": consensus["answer_counts"],
                    "retained": consensus["retained"],
                    "retained_candidate_ids": consensus["retained_candidate_ids"],
                    "best_candidate_id": consensus["best_candidate_id"],
                    "representative_strategy": consensus["representative_strategy"],
                }
                enriched["retained_candidates"] = retained_candidates
                enriched["best_candidate"] = best_candidate
                processed.append(enriched)
                continue

    write_jsonl(output_path, processed, append=False)
    logging.info("Wrote %s voted records to %s", len(processed), output_path)


if __name__ == "__main__":
    main()
