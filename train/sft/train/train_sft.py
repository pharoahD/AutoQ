import argparse
import inspect
import json
import logging
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoq.cli_config import add_config_arg, parse_args_with_config
from paths import SFT_DATA_PATH


try:
    import wandb
except ImportError:  # pragma: no cover - optional dependency
    wandb = None


logging.basicConfig(level=logging.INFO)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the GSM8K questioner with SFT.")
    add_config_arg(parser)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--run-name", default="gsm8k-default")
    parser.add_argument("--split", default="train")
    parser.add_argument("--model-name-or-path", default="/Mistral-7B-Instruct-v0.2/")
    parser.add_argument("--tokenizer-name-or-path", default=None)
    parser.add_argument("--output-dir", default="outputs/models/m0")
    parser.add_argument("--model-max-length", type=int, default=1024)
    parser.add_argument("--validation-split-size", type=float, default=0.05)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2.0e-05)
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--evaluation-strategy", default="epoch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-strategy", default="epoch")
    parser.add_argument("--report-to", default="wandb")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--do-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--logging-strategy", default="steps")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb-project", default="gsm8k-questioner")
    parser.add_argument("--wandb-name", default="gsm8k-questioner-train")
    return parse_args_with_config(parser, section="train")


def resolve_dataset_path(args: argparse.Namespace) -> Path:
    if args.dataset_path:
        return Path(args.dataset_path)
    return SFT_DATA_PATH / args.run_name / f"{args.split}.json"


def load_targets(dataset_path: Path):
    with dataset_path.open("r", encoding="utf-8-sig") as handle:
        raw_targets = json.load(handle)
    if raw_targets and isinstance(raw_targets[0], dict) and "messages" in raw_targets[0]:
        return raw_targets
    return [{"messages": item, "metadata": {}} for item in raw_targets]


def _split_target_records(
    records,
    *,
    validation_split_size: float,
    seed: int,
):
    if not records:
        raise ValueError("Received empty SFT dataset.")

    if validation_split_size <= 0 or len(records) <= 1:
        return records, []

    grouped = {}
    for record_index, record in enumerate(records):
        metadata = record.get("metadata") or {}
        example_idx = metadata.get("example_idx")
        group_key = ("example_idx", example_idx) if example_idx is not None else ("record", record_index)
        grouped.setdefault(group_key, []).append(record)

    group_keys = list(grouped.keys())
    if len(group_keys) <= 1:
        return records, []

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    eval_group_count = int(round(len(group_keys) * validation_split_size))
    eval_group_count = max(1, eval_group_count)
    eval_group_count = min(eval_group_count, len(group_keys) - 1)

    eval_keys = set(group_keys[:eval_group_count])
    train_records = []
    eval_records = []
    for group_key, group_records in grouped.items():
        if group_key in eval_keys:
            eval_records.extend(group_records)
        else:
            train_records.extend(group_records)

    return train_records, eval_records


def _load_model(AutoModelForCausalLM, torch, model_name_or_path: str, bf16: bool):
    preferred_dtype = torch.bfloat16 if bf16 else torch.float16
    model_kwargs = {
        "device_map": "auto",
        "offload_buffers": False,
    }
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=preferred_dtype,
            **model_kwargs,
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=preferred_dtype,
            **model_kwargs,
        )


def _build_training_arguments_kwargs(args: argparse.Namespace, TrainingArguments) -> dict:
    signature = inspect.signature(TrainingArguments.__init__)
    supported = set(signature.parameters)

    kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "save_total_limit": args.save_total_limit,
        "seed": args.seed,
        "save_strategy": args.save_strategy,
        "report_to": [] if args.report_to.lower() == "none" else args.report_to,
        "bf16": args.bf16,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_ratio": args.warmup_ratio,
        "do_eval": args.do_eval,
        "logging_steps": args.logging_steps,
        "logging_strategy": args.logging_strategy,
        "gradient_checkpointing": args.gradient_checkpointing,
    }

    evaluation_strategy = args.evaluation_strategy if args.do_eval else "no"
    if "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = evaluation_strategy
    elif "eval_strategy" in supported:
        kwargs["eval_strategy"] = evaluation_strategy

    return {key: value for key, value in kwargs.items() if key in supported}


def _build_trainer_kwargs(
    *,
    Trainer,
    model,
    tokenizer,
    training_args,
    train_dataset,
    eval_dataset,
    data_collator,
) -> dict:
    signature = inspect.signature(Trainer.__init__)
    supported = set(signature.parameters)

    kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
    }
    if "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    elif "processing_class" in supported:
        kwargs["processing_class"] = tokenizer

    return kwargs


def main() -> None:
    args = parse_args()
    dataset_path = resolve_dataset_path(args)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Could not find SFT dataset at {dataset_path}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        from utils import DataCollatorForSupervisedDataset, preprocess
    except ImportError as exc:  # pragma: no cover - runtime dependency check
        raise ImportError(
            "Training requires torch, transformers, and the existing training utilities to be installed."
        ) from exc

    logging.info("Training from dataset: %s", dataset_path)
    logging.info("Output dir: %s", args.output_dir)
    logging.info("Max seq length: %s", args.model_max_length)
    logging.info("Devices: %s", torch.cuda.device_count())

    if args.report_to == "wandb":
        if wandb is None:
            raise ImportError("wandb is not installed, but --report-to wandb was requested.")
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config=vars(args),
        )

    tokenizer_name_or_path = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        model_max_length=args.model_max_length,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = _load_model(
        AutoModelForCausalLM=AutoModelForCausalLM,
        torch=torch,
        model_name_or_path=args.model_name_or_path,
        bf16=args.bf16,
    )
    if args.gradient_checkpointing:
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    target_records = load_targets(dataset_path)
    if args.do_eval:
        train_records, eval_records = _split_target_records(
            target_records,
            validation_split_size=args.validation_split_size,
            seed=args.seed,
        )
    else:
        train_records, eval_records = target_records, []

    effective_do_eval = args.do_eval and bool(eval_records)
    if args.do_eval and not effective_do_eval:
        logging.warning("Evaluation was requested, but no held-out examples were available after grouped splitting.")
    args.do_eval = effective_do_eval

    training_args = TrainingArguments(**_build_training_arguments_kwargs(args, TrainingArguments))
    os.makedirs(training_args.output_dir, exist_ok=True)
    os.makedirs(Path(training_args.output_dir) / "final", exist_ok=True)

    train_targets = [item["messages"] for item in train_records]
    eval_targets = [item["messages"] for item in eval_records]
    train_dataset = preprocess(targets=train_targets, tokenizer=tokenizer).shuffle(seed=args.seed)
    eval_dataset = preprocess(targets=eval_targets, tokenizer=tokenizer) if eval_targets else None

    train_example_ids = {
        (item.get("metadata") or {}).get("example_idx")
        for item in train_records
        if (item.get("metadata") or {}).get("example_idx") is not None
    }
    eval_example_ids = {
        (item.get("metadata") or {}).get("example_idx")
        for item in eval_records
        if (item.get("metadata") or {}).get("example_idx") is not None
    }
    logging.info(
        "Grouped split: %s train samples from %s examples, %s eval samples from %s examples",
        len(train_records),
        len(train_example_ids) or "unknown",
        len(eval_records),
        len(eval_example_ids) or "unknown",
    )

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    trainer = Trainer(
        **_build_trainer_kwargs(
            Trainer=Trainer,
            model=model,
            tokenizer=tokenizer,
            training_args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
    )

    trainer.train()
    final_dir = Path(training_args.output_dir) / "final"
    trainer.save_model(output_dir=str(final_dir))


if __name__ == "__main__":
    main()
