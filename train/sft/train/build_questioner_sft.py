import argparse
import json
import sys
from pathlib import Path


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "autoq").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate repo root for autoq imports.")


_bootstrap_repo_root()

from autoq.conversation import build_questioner_sft_samples
from autoq.cli_config import add_config_arg, parse_args_with_config
from autoq.data import read_jsonl
from autoq.paths import SFT_DIR, VOTE_DIR, ensure_dir
from autoq.progress import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build questioner SFT data from voted math dialogues.")
    add_config_arg(parser)
    parser.add_argument("--run-name", default="autoq-default")
    parser.add_argument("--split", default="train")
    parser.add_argument("--input-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--selection",
        choices=["representative", "all_retained"],
        default="representative",
        help="How to convert retained consensus dialogues into SFT samples.",
    )
    return parse_args_with_config(parser, section="build")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path) if args.input_path else VOTE_DIR / args.run_name / f"{args.split}.jsonl"
    output_dir = ensure_dir(SFT_DIR / args.run_name)
    output_path = Path(args.output_path) if args.output_path else output_dir / f"{args.split}.json"

    records = read_jsonl(input_path)
    records = records[args.start_idx :] if args.limit is None else records[args.start_idx : args.start_idx + args.limit]
    samples = []
    with tqdm(records, total=len(records), desc="Build SFT", unit="prob", colour="magenta") as progress:
        for record in progress:
            progress.set_postfix(example=record["example_idx"], selection=args.selection)
            retained_candidates = record.get("retained_candidates") or []
            if retained_candidates and args.selection == "all_retained":
                for candidate in retained_candidates:
                    samples.extend(build_questioner_sft_samples(record, candidate))
                continue

            best_candidate = record.get("best_candidate")
            if best_candidate is not None:
                samples.extend(build_questioner_sft_samples(record, best_candidate))

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, indent=2, ensure_ascii=False)

    print(f"Wrote {len(samples)} SFT samples to {output_path}")


if __name__ == "__main__":
    main()
