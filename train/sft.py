"""Supervised Fine-Tuning (SFT) script for TaxReasoner using Unsloth + 4-bit QLoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_PRESETS: dict[str, str] = {
    "0.8B": "Qwen/Qwen3.5-0.8B",
    "2B": "Qwen/Qwen3.5-2B",
}

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class SftConfig(BaseModel):
    """Validated SFT + QLoRA training configuration."""

    model_config = ConfigDict(frozen=True)

    model_size: Literal["0.8B", "2B"] = "2B"
    model_name: str | None = None
    dataset_path: Path = Path("data/sft.jsonl")
    output_dir: Path = Path("checkpoints/sft")

    max_seq_length: int = Field(default=2048, ge=512, le=8192)
    load_in_4bit: bool = True

    lora_r: int = Field(default=16, ge=16, le=32)
    lora_alpha: int = Field(default=32, ge=16, le=64)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=0.2)
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES

    num_train_epochs: float = Field(default=2.0, ge=1.0, le=2.0)
    per_device_train_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0)
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=100, ge=1)
    seed: int = 42

    use_wandb: bool = True
    wandb_project: str = "taxreasoner-sft"
    wandb_run_name: str | None = None
    dry_run: bool = False

    @model_validator(mode="after")
    def _resolve_defaults(self) -> SftConfig:
        if self.model_name is None:
            object.__setattr__(self, "model_name", MODEL_PRESETS[self.model_size])
        if self.wandb_run_name is None:
            object.__setattr__(
                self,
                "wandb_run_name",
                f"sft-qwen3.5-{self.model_size.lower()}-r{self.lora_r}",
            )
        return self


def _inspect_dataset(dataset_path: Path) -> dict[str, Any]:
    """Read SFT JSONL metadata and validate conversational schema without heavy deps."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"SFT dataset not found: {dataset_path}")

    row_count = 0
    families: dict[str, int] = {}
    sample_roles: list[str] | None = None
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_count += 1
            fam = str(row.get("task_family", "unknown"))
            families[fam] = families.get(fam, 0) + 1
            if sample_roles is None:
                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    raise ValueError(
                        f"Expected 'messages' list in {dataset_path} row 1; got {type(msgs).__name__}"
                    )
                sample_roles = [str(m.get("role", "")) for m in msgs]

    if row_count == 0:
        raise ValueError(f"SFT dataset is empty: {dataset_path}")

    return {
        "path": str(dataset_path),
        "num_rows": row_count,
        "family_counts": families,
        "sample_message_roles": sample_roles,
    }


def _format_row_to_text(row: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    """Apply chat template to a dataset row's `messages` list."""
    text = tokenizer.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def run_sft(cfg: SftConfig) -> dict[str, Any]:
    """Validate config/dataset (and exit early if --dry-run) or launch Unsloth QLoRA SFT."""
    dataset_summary = _inspect_dataset(cfg.dataset_path)
    resolved_payload = {
        "mode": "dry_run" if cfg.dry_run else "train",
        "config": json.loads(cfg.model_dump_json()),
        "dataset": dataset_summary,
    }
    if cfg.dry_run:
        return resolved_payload

    # Lazy-import GPU/training stack so dry-run & CPU syntax checks work cleanly.
    import os

    import torch
    from datasets import load_dataset
    from trl import SFTConfig as TrlSFTConfig
    from trl import SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported

    if cfg.use_wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        dtype=None,
        load_in_4bit=cfg.load_in_4bit,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=list(cfg.target_modules),
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )

    raw_dataset = load_dataset("json", data_files=str(cfg.dataset_path), split="train")
    formatted_dataset = raw_dataset.map(
        lambda row: _format_row_to_text(row, tokenizer),
        remove_columns=[c for c in raw_dataset.column_names if c != "text"],
    )

    use_bf16 = is_bfloat16_supported()
    training_args = TrlSFTConfig(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        seed=cfg.seed,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        packing=False,
        report_to="wandb" if cfg.use_wandb else "none",
        run_name=cfg.wandb_run_name,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted_dataset,
        args=training_args,
    )
    train_result = trainer.train()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        **resolved_payload,
        "metrics": dict(train_result.metrics),
        "saved_to": str(cfg.output_dir),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser supporting 0.8B / 2B presets, QLoRA, W&B, and --dry-run."""
    parser = argparse.ArgumentParser(description="TaxReasoner Unsloth 4-bit QLoRA SFT trainer.")
    parser.add_argument("--model-size", choices=["0.8B", "2B"], default="2B")
    parser.add_argument("--model-name", default=None, help="Optional HF repo or local model override.")
    parser.add_argument("--dataset", dest="dataset_path", default="data/sft.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/sft")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (16-32).")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", dest="num_train_epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", dest="per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--grad-accum", dest="gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default="taxreasoner-sft")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config & dataset schema and print resolved settings without GPU training.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = SftConfig(
        model_size=args.model_size,
        model_name=args.model_name,
        dataset_path=Path(args.dataset_path),
        output_dir=Path(args.output_dir),
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        dry_run=args.dry_run,
    )
    summary = run_sft(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
