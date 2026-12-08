"""Tests for datagen/ sampler, held-out templates, and split generation."""

from __future__ import annotations

import json
from pathlib import Path

from datagen.generate import ALL_FAMILIES, generate_all_splits, generate_split
from datagen.templates import HELDOUT_TEMPLATES, TRAIN_TEMPLATES


def test_train_and_heldout_template_ids_are_disjoint() -> None:
    train_ids = {t.template_id for pool in TRAIN_TEMPLATES.values() for t in pool}
    heldout_ids = {t.template_id for pool in HELDOUT_TEMPLATES.values() for t in pool}
    assert train_ids
    assert heldout_ids
    assert train_ids.isdisjoint(heldout_ids)


def test_generate_split_is_stratified_and_deterministic() -> None:
    rows_a = generate_split(split="sft", count=20, seed=123)
    rows_b = generate_split(split="sft", count=20, seed=123)
    assert rows_a == rows_b
    counts = {fam: 0 for fam in ALL_FAMILIES}
    for row in rows_a:
        counts[row["task_family"]] += 1
        assert "messages" in row and len(row["messages"]) == 3
        assert "<think>" in row["completion"] and "<answer>" in row["completion"]
    assert all(v == 4 for v in counts.values())


def test_generate_all_splits_writes_files_and_manifest(tmp_path: Path) -> None:
    manifest = generate_all_splits(
        out_dir=tmp_path,
        sft_count=10,
        grpo_count=10,
        bench_count=10,
        hard_count=5,
        base_seed=7,
    )
    assert (tmp_path / "manifest.json").exists()
    for split_name, expected_n in [("sft", 10), ("grpo", 10), ("bench", 10), ("hard", 5)]:
        fpath = tmp_path / f"{split_name}.jsonl"
        assert fpath.exists()
        lines = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == expected_n

    train_tids = set(manifest["splits"]["sft"]["template_ids"]) | set(manifest["splits"]["grpo"]["template_ids"])
    eval_tids = set(manifest["splits"]["bench"]["template_ids"]) | set(manifest["splits"]["hard"]["template_ids"])
    assert train_tids.isdisjoint(eval_tids)
