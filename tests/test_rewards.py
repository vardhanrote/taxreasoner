"""Unit tests for GRPO rewards in train/rewards.py."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest

from datagen.formatter import format_completion
from taxcalc import (
    GstInvoiceInput,
    GstLineItemInput,
    NewRegimeIncomeTaxInput,
    calculate_gst_invoice,
    calculate_new_regime_tax,
)
from train.rewards import RewardConfig, compute_reward, grpo_reward_fn


def _gt_dict(model: Any) -> dict[str, Any]:
    return json.loads(json.dumps(model.model_dump(), default=str))


def test_perfect_oracle_completion_gets_full_reward() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    comp = format_completion("new_regime_income_tax", out)
    res = compute_reward(comp, _gt_dict(out), "new_regime_income_tax")
    assert res.format_valid is True
    assert res.within_1_inr is True
    assert res.exact_reward == 1.0
    assert res.partial_credit_reward == 0.5
    assert res.format_reward == 0.25
    assert res.length_penalty == 0.0
    assert res.total_reward == 1.75


def test_exact_answer_tolerance_within_one_rupee() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt = _gt_dict(out)  # final_tax = 97500.00

    within_1 = (
        "<think>Step 1: Taxable 1425000, slab tax 93750, final 97500.</think>"
        '<answer>{"final_tax": "97501.00"}</answer>'
    )
    res_ok = compute_reward(within_1, gt, "new_regime_income_tax")
    assert res_ok.within_1_inr is True
    assert res_ok.exact_reward == 1.0

    outside_1 = (
        "<think>Step 1: Taxable 1425000, slab tax 93750, final 97500.</think>"
        '<answer>{"final_tax": "97501.01"}</answer>'
    )
    res_bad = compute_reward(outside_1, gt, "new_regime_income_tax")
    assert res_bad.within_1_inr is False
    assert res_bad.exact_reward == 0.0
    assert res_bad.partial_credit_reward > 0.0


def test_intermediate_partial_credit_requires_think_and_scales_with_coverage() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt = _gt_dict(out)
    # Non-zero targets in gt.steps: 1500000, 75000, 1425000, 93750, 97500 (5 targets)
    partial_comp = (
        "<think>Gross salary is 1500000, standard deduction is 75000, taxable is 1425000.</think>"
        '<answer>{"final_tax": "90000"}</answer>'
    )
    res = compute_reward(partial_comp, gt, "new_regime_income_tax")
    assert res.exact_reward == 0.0
    assert res.step_coverage == pytest.approx(0.6)
    assert res.partial_credit_reward == pytest.approx(0.3)
    assert res.format_reward == 0.25  # Gate opened by step_coverage >= 0.2


def test_gated_format_reward_blocks_tag_spam_and_unparseable_answers() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt = _gt_dict(out)

    # Empty or junk reasoning + wrong answer -> format_reward must be 0.0
    spam = "<think>I guess the tax is small.</think><answer>{\"final_tax\": \"500\"}</answer>"
    res_spam = compute_reward(spam, gt, "new_regime_income_tax")
    assert res_spam.format_valid is True
    assert res_spam.format_reward == 0.0
    assert res_spam.total_reward == 0.0

    # Valid tags, non-numeric answer -> format_reward = 0.0
    unparseable = "<think>1500000 minus 75000</think><answer>Not sure</answer>"
    res_unparseable = compute_reward(unparseable, gt, "new_regime_income_tax")
    assert res_unparseable.format_reward == 0.0

    # Missing <think> tag -> format_reward = 0.0 and partial_credit = 0.0
    no_think = '<answer>{"final_tax": "97500"}</answer>'
    res_no_think = compute_reward(no_think, gt, "new_regime_income_tax")
    assert res_no_think.exact_reward == 1.0
    assert res_no_think.partial_credit_reward == 0.0
    assert res_no_think.format_reward == 0.0


def test_gated_format_reward_exact_only_mode() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt = _gt_dict(out)
    cfg = RewardConfig(format_gate_mode="exact_only")

    partial_wrong = (
        "<think>1500000 - 75000 = 1425000</think>"
        '<answer>{"final_tax": "90000"}</answer>'
    )
    res = compute_reward(partial_wrong, gt, "new_regime_income_tax", config=cfg)
    assert res.partial_credit_reward > 0.0
    assert res.format_reward == 0.0


def test_length_penalty_ramps_and_clamps() -> None:
    out = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    gt = _gt_dict(out)
    comp = format_completion("new_regime_income_tax", out)
    cfg = RewardConfig(soft_max_chars=1000, hard_max_chars=2000, max_length_penalty=0.5)

    at_soft = compute_reward(comp, gt, "new_regime_income_tax", config=cfg, completion_length_override=1000)
    at_mid = compute_reward(comp, gt, "new_regime_income_tax", config=cfg, completion_length_override=1500)
    beyond_hard = compute_reward(comp, gt, "new_regime_income_tax", config=cfg, completion_length_override=3000)

    assert at_soft.length_penalty == 0.0
    assert at_mid.length_penalty == pytest.approx(-0.25)
    assert beyond_hard.length_penalty == pytest.approx(-0.5)
    assert beyond_hard.total_reward == pytest.approx(1.25)


def test_grpo_reward_fn_batch_and_conversational_messages() -> None:
    out1 = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1500000")))
    out2 = calculate_gst_invoice(
        GstInvoiceInput(
            supplier_state="Karnataka",
            buyer_state="Karnataka",
            line_items=[
                GstLineItemInput(description="Soap", unit_price=Decimal("1000"), gst_rate=Decimal("0.05"))
            ],
        )
    )

    comp1 = format_completion("new_regime_income_tax", out1)
    comp2_chat = [{"role": "assistant", "content": format_completion("gst_invoice", out2)}]

    rewards = grpo_reward_fn(
        completions=[comp1, comp2_chat],
        ground_truth=[_gt_dict(out1), _gt_dict(out2)],
        task_family=["new_regime_income_tax", "gst_invoice"],
    )
    assert rewards == [1.75, 1.75]


def test_grpo_reward_fn_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError, match="identical batch lengths"):
        grpo_reward_fn(completions=["a"], ground_truth=[], task_family=[])
