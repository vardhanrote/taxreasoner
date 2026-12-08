"""Tests for shared <think>/<answer> parser and eval/run.py harness."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from datagen.generate import generate_all_splits
from eval import parse_indian_number, parse_response, score_prediction
from eval.run import evaluate_dataset
from taxcalc import NewRegimeIncomeTaxInput, calculate_new_regime_tax


def test_parse_indian_number_formats() -> None:
    assert parse_indian_number("₹12,75,000") == Decimal("1275000")
    assert parse_indian_number("Rs. 1,84,080.00") == Decimal("184080.00")
    assert parse_indian_number("INR 10400") == Decimal("10400")
    assert parse_indian_number("not-a-number") is None


def test_parse_response_json_and_kv_fallback() -> None:
    json_resp = (
        "<think>\nStep 1: Taxable income = ₹18,85,000.\n"
        "Step 2: Slab tax = ₹1,77,000.\nStep 3: Cess = ₹7,080.\n</think>\n"
        '<answer>\n{"final_tax": "184080.00"}\n</answer>'
    )
    parsed = parse_response(json_resp)
    assert parsed.format_valid is True
    assert len(parsed.think_steps) == 3
    assert Decimal("1885000") in parsed.extracted_think_numbers
    assert parsed.predicted_final_tax == Decimal("184080.00")

    kv_resp = (
        "<think>\n1. Taxable = 12,10,000\n2. Marginal relief leaves 10,000 + 4% cess = 10,400\n</think>\n"
        "<answer>\nrecommended_regime: new\nfinal_tax: ₹10,400\n</answer>"
    )
    parsed_kv = parse_response(kv_resp)
    assert parsed_kv.format_valid is True
    assert parsed_kv.predicted_final_tax == Decimal("10400")
    assert parsed_kv.predicted_fields["recommended_regime"] == "new"


def test_parse_response_detects_invalid_tag_order_or_missing_tags() -> None:
    bad_order = "<answer>100</answer><think>reasoning</think>"
    assert parse_response(bad_order).format_valid is False
    missing = "Final tax is 100"
    assert parse_response(missing).format_valid is False


def test_score_prediction_step_coverage_and_exact_match() -> None:
    gt = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt_dict = json.loads(json.dumps(gt.model_dump(), default=str))
    completion = (
        "<think>\n"
        "Step 1: GTI 1500000.\nStep 2: Deductions 75000.\nStep 3: Taxable 1425000.\n"
        "Step 4: Slab tax 93750.\nStep 5: Cess + tax = 97500.\n"
        "</think>\n<answer>{\"final_tax\": \"97500.00\"}</answer>"
    )
    parsed = parse_response(completion)
    scored = score_prediction(parsed, gt_dict, "new_regime_income_tax")
    assert scored.format_valid is True
    assert scored.exact_match is True
    assert scored.step_coverage == 1.0


def test_evaluate_dataset_oracle_and_predictions_backends(tmp_path: Path) -> None:
    generate_all_splits(
        out_dir=tmp_path,
        sft_count=5,
        grpo_count=5,
        bench_count=10,
        hard_count=5,
        base_seed=99,
    )
    oracle_report = evaluate_dataset(dataset_path=tmp_path / "bench.jsonl", backend="oracle")
    assert oracle_report["overall"]["n"] == 10
    assert oracle_report["overall"]["format_rate"] == 1.0
    assert oracle_report["overall"]["exact_accuracy"] == 1.0
    assert oracle_report["overall"]["mean_step_coverage"] == 1.0

    hard_report = evaluate_dataset(dataset_path=tmp_path / "hard.jsonl", backend="oracle")
    assert hard_report["overall"]["exact_accuracy"] == 1.0

    # Test predictions file backend
    pred_path = tmp_path / "preds.jsonl"
    bench_rows = [json.loads(ln) for ln in (tmp_path / "bench.jsonl").read_text(encoding="utf-8").splitlines()]
    with pred_path.open("w", encoding="utf-8") as handle:
        for row in bench_rows:
            comp = f"<think>Step 1</think><answer>{json.dumps(row['answer_payload'])}</answer>"
            handle.write(json.dumps({"id": row["id"], "completion": comp}) + "\n")
    pred_report = evaluate_dataset(
        dataset_path=tmp_path / "bench.jsonl",
        backend="predictions",
        predictions_path=pred_path,
    )
    assert pred_report["overall"]["exact_accuracy"] == 1.0
