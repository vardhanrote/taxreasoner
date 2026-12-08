"""Dataset generator for SFT, GRPO, held-out bench, and hard splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Literal

from datagen.formatter import extract_answer_payload, format_completion
from datagen.sampler import Difficulty, sample_profile
from datagen.templates import SYSTEM_INSTRUCTION, render_prompt
from taxcalc import TaskFamily, load_rules, solve_task

SplitName = Literal["sft", "grpo", "bench", "hard"]

ALL_FAMILIES: tuple[TaskFamily, ...] = (
    "new_regime_income_tax",
    "regime_comparison",
    "rebate_marginal_relief",
    "gst_invoice",
    "multi_step_word_problem",
)


def _split_config(split: SplitName) -> tuple[bool, Difficulty]:
    if split in ("sft", "grpo"):
        return False, "standard"
    if split == "bench":
        return True, "standard"
    if split == "hard":
        return True, "hard"
    raise ValueError(f"Unknown split: {split}")


def generate_split(
    *,
    split: SplitName,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate `count` deterministic records stratified across all 5 task families."""
    rng = random.Random(seed)
    rules = load_rules("2026-27")
    use_heldout, difficulty = _split_config(split)
    records: list[dict[str, Any]] = []

    for idx in range(count):
        family = ALL_FAMILIES[idx % len(ALL_FAMILIES)]
        profile = sample_profile(family, rng, difficulty=difficulty)
        output = solve_task(family, profile, rules=rules)
        template_id, prompt_text = render_prompt(
            family,
            profile,
            rng,
            use_heldout_templates=use_heldout,
        )
        completion = format_completion(family, output)
        ground_truth = json.loads(json.dumps(output.model_dump(), default=str))

        record: dict[str, Any] = {
            "id": f"{split}-{idx:05d}",
            "split": split,
            "task_family": family,
            "difficulty": difficulty,
            "template_id": template_id,
            "system": SYSTEM_INSTRUCTION,
            "prompt": prompt_text,
            "input_payload": json.loads(json.dumps(profile.model_dump(), default=str)),
            "ground_truth": ground_truth,
            "answer_payload": extract_answer_payload(family, output),
        }
        if split == "sft":
            record["completion"] = completion
            record["messages"] = [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": completion},
            ]
        records.append(record)

    return records


def generate_all_splits(
    *,
    out_dir: str | Path,
    sft_count: int = 3000,
    grpo_count: int = 8000,
    bench_count: int = 500,
    hard_count: int = 100,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Generate SFT, GRPO, held-out bench, and hard JSONL files + manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    split_specs: list[tuple[SplitName, int, int]] = [
        ("sft", sft_count, base_seed + 1),
        ("grpo", grpo_count, base_seed + 2),
        ("bench", bench_count, base_seed + 3),
        ("hard", hard_count, base_seed + 4),
    ]

    manifest: dict[str, Any] = {"base_seed": base_seed, "splits": {}}
    for split_name, count, seed in split_specs:
        rows = generate_split(split=split_name, count=count, seed=seed)
        file_path = out_path / f"{split_name}.jsonl"
        with file_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        family_counts: dict[str, int] = {f: 0 for f in ALL_FAMILIES}
        template_ids: set[str] = set()
        for row in rows:
            family_counts[row["task_family"]] += 1
            template_ids.add(row["template_id"])

        manifest["splits"][split_name] = {
            "path": str(file_path),
            "count": len(rows),
            "family_counts": family_counts,
            "template_ids": sorted(template_ids),
        }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TaxReasoner SFT/GRPO/bench/hard datasets.")
    parser.add_argument("--out-dir", default="data", help="Output directory for JSONL splits.")
    parser.add_argument("--sft", type=int, default=3000, help="SFT split size (default: 3000).")
    parser.add_argument("--grpo", type=int, default=8000, help="GRPO split size (default: 8000).")
    parser.add_argument("--bench", type=int, default=500, help="Held-out bench size (default: 500).")
    parser.add_argument("--hard", type=int, default=100, help="Hard edge-case split size (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    args = parser.parse_args()

    manifest = generate_all_splits(
        out_dir=args.out_dir,
        sft_count=args.sft,
        grpo_count=args.grpo,
        bench_count=args.bench,
        hard_count=args.hard,
        base_seed=args.seed,
    )
    print(json.dumps({k: v["count"] for k, v in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
