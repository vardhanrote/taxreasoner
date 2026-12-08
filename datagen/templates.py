"""Prompt templates with strict train vs. held-out benchmark separation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable

from pydantic import BaseModel

from taxcalc import (
    GstInvoiceInput,
    MultiStepWordProblemInput,
    NewRegimeIncomeTaxInput,
    RebateMarginalReliefInput,
    RegimeComparisonInput,
    TaskFamily,
)


def fmt_inr(amount: Decimal, style: str = "symbol") -> str:
    """Format an amount in Indian numbering (e.g. ₹12,75,000) or plain digits."""
    val = int(amount) if amount == amount.to_integral_value() else float(amount)
    if style == "plain":
        return f"INR {val}"
    s = f"{int(amount)}"
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        grouped = ",".join(reversed(groups)) + "," + last3
    else:
        grouped = s
    if amount != amount.to_integral_value():
        frac = f"{amount:.2f}".split(".")[1]
        grouped = f"{grouped}.{frac}"
    prefix = "₹" if style == "symbol" else "Rs. "
    return f"{prefix}{grouped}"


@dataclass(frozen=True)
class PromptTemplate:
    """Versioned prompt template tagged by train/held-out split role."""

    template_id: str
    task_family: TaskFamily
    is_heldout: bool
    render: Callable[[BaseModel, str], str]


SYSTEM_INSTRUCTION = (
    "You are TaxReasoner for Indian Income Tax and GST (FY 2026-27 / Tax Year 2026-27). "
    "Show every calculation step inside <think>...</think> and provide the final result "
    "inside <answer>...</answer> as JSON with `final_tax`."
)


# ---------------------------------------------------------------------------
# Family 1 Templates
# ---------------------------------------------------------------------------


def _f1_train_1(p: NewRegimeIncomeTaxInput, style: str) -> str:
    return (
        f"Compute total income tax payable (including 4% Health and Education Cess) for FY 2026-27 "
        f"under the New Tax Regime (Section 202(1)) for a {p.residency.replace('_', ' ')}:\n"
        f"- Gross Salary: {fmt_inr(p.gross_salary, style)}\n"
        f"- Regular Pension: {fmt_inr(p.pension, style)}\n"
        f"- Family Pension: {fmt_inr(p.family_pension, style)}\n"
        f"- FD Interest: {fmt_inr(p.fd_interest, style)}\n"
        f"- Savings Interest: {fmt_inr(p.savings_interest, style)}\n"
        f"- Other Income: {fmt_inr(p.other_income, style)}\n"
        f"- Basic + DA: {fmt_inr(p.basic_plus_da, style)}\n"
        f"- Employer NPS Contribution: {fmt_inr(p.employer_nps_contribution, style)}"
    )


def _f1_train_2(p: NewRegimeIncomeTaxInput, style: str) -> str:
    parts = []
    if p.gross_salary > 0:
        parts.append(f"salary of {fmt_inr(p.gross_salary, style)}")
    if p.pension > 0:
        parts.append(f"pension of {fmt_inr(p.pension, style)}")
    if p.family_pension > 0:
        parts.append(f"family pension of {fmt_inr(p.family_pension, style)}")
    if p.fd_interest > 0:
        parts.append(f"fixed deposit interest of {fmt_inr(p.fd_interest, style)}")
    if p.savings_interest > 0:
        parts.append(f"savings interest of {fmt_inr(p.savings_interest, style)}")
    if p.other_income > 0:
        parts.append(f"other income of {fmt_inr(p.other_income, style)}")
    nps_note = (
        f" Their employer also contributes {fmt_inr(p.employer_nps_contribution, style)} to NPS "
        f"on Basic+DA of {fmt_inr(p.basic_plus_da, style)}."
        if p.employer_nps_contribution > 0
        else ""
    )
    return (
        f"For Tax Year 2026-27, a {p.residency.replace('_', ' ')} reports "
        + ", ".join(parts)
        + f".{nps_note} Calculate their final tax liability under the default New Tax Regime."
    )


def _f1_heldout_1(p: NewRegimeIncomeTaxInput, style: str) -> str:
    return (
        f"[FY 2026-27 Assessment] Determine the net income tax payable (with surcharge if any and 4% cess) "
        f"under default Section 202(1) slabs for a {p.residency.replace('_', ' ')} taxpayer earning "
        f"salary={fmt_inr(p.gross_salary, style)}, pension={fmt_inr(p.pension, style)}, "
        f"family_pension={fmt_inr(p.family_pension, style)}, FD_interest={fmt_inr(p.fd_interest, style)}, "
        f"savings_interest={fmt_inr(p.savings_interest, style)}, other={fmt_inr(p.other_income, style)}, "
        f"Basic+DA={fmt_inr(p.basic_plus_da, style)}, employer_NPS={fmt_inr(p.employer_nps_contribution, style)}."
    )


def _f1_heldout_2(p: NewRegimeIncomeTaxInput, style: str) -> str:
    return (
        f"Using the Income-tax Act, 2025 (FY 2026-27), compute step-by-step New Regime tax for an "
        f"individual ({p.residency}) with the following annual inflows: gross salary {fmt_inr(p.gross_salary, style)}, "
        f"pension {fmt_inr(p.pension, style)}, family pension {fmt_inr(p.family_pension, style)}, "
        f"FD interest {fmt_inr(p.fd_interest, style)}, savings interest {fmt_inr(p.savings_interest, style)}, "
        f"miscellaneous income {fmt_inr(p.other_income, style)}. Employer NPS paid: {fmt_inr(p.employer_nps_contribution, style)} "
        f"(Basic+DA: {fmt_inr(p.basic_plus_da, style)})."
    )


# ---------------------------------------------------------------------------
# Family 2 Templates
# ---------------------------------------------------------------------------


def _f2_train_1(p: RegimeComparisonInput, style: str) -> str:
    return (
        f"Compare Old vs New Tax Regime for FY 2026-27 and state the cheaper regime and both tax amounts.\n"
        f"Profile: age={p.age}, residency={p.residency}, employer_type={p.employer_type}, city={p.city}\n"
        f"Income: salary={fmt_inr(p.gross_salary, style)}, basic+DA={fmt_inr(p.basic_plus_da, style)}, "
        f"pension={fmt_inr(p.pension, style)}, FD_interest={fmt_inr(p.fd_interest, style)}, "
        f"savings_interest={fmt_inr(p.savings_interest, style)}, employer_NPS={fmt_inr(p.employer_nps_contribution, style)}\n"
        f"Old-regime claims: HRA={fmt_inr(p.hra_received, style)}, rent_paid={fmt_inr(p.actual_rent_paid, style)}, "
        f"home_loan_interest={fmt_inr(p.home_loan_interest_self_occupied, style)}, 80C={fmt_inr(p.sec_123_80c_investments, style)}, "
        f"80CCD(1B)={fmt_inr(p.sec_124_80ccd1b_nps_self, style)}, 80D_self={fmt_inr(p.sec_126_80d_self_family, style)}, "
        f"80D_parents={fmt_inr(p.sec_126_80d_parents, style)} (parents_senior={p.parents_senior_citizen})."
    )


def _f2_heldout_1(p: RegimeComparisonInput, style: str) -> str:
    return (
        f"Which FY 2026-27 tax regime minimizes liability for a {p.age}-year-old {p.residency.replace('_', ' ')} "
        f"residing in {p.city} ({p.employer_type.replace('_', ' ')})? "
        f"Inputs: gross salary {fmt_inr(p.gross_salary, style)}, pension {fmt_inr(p.pension, style)}, "
        f"Basic+DA {fmt_inr(p.basic_plus_da, style)}, FD interest {fmt_inr(p.fd_interest, style)}, "
        f"savings interest {fmt_inr(p.savings_interest, style)}, employer NPS {fmt_inr(p.employer_nps_contribution, style)}. "
        f"Old regime deductions: HRA received {fmt_inr(p.hra_received, style)}, rent paid {fmt_inr(p.actual_rent_paid, style)}, "
        f"self-occupied home loan interest {fmt_inr(p.home_loan_interest_self_occupied, style)}, "
        f"Sec 123/80C {fmt_inr(p.sec_123_80c_investments, style)}, Sec 124/80CCD(1B) {fmt_inr(p.sec_124_80ccd1b_nps_self, style)}, "
        f"Sec 126/80D self {fmt_inr(p.sec_126_80d_self_family, style)} and parents {fmt_inr(p.sec_126_80d_parents, style)} "
        f"(parents senior={p.parents_senior_citizen}). Return recommended_regime, both taxes, and final_tax."
    )


# ---------------------------------------------------------------------------
# Family 3 Templates
# ---------------------------------------------------------------------------


def _f3_train_1(p: RebateMarginalReliefInput, style: str) -> str:
    return (
        f"Compute FY 2026-27 tax after Section 156 rebate and/or marginal relief (including 4% cess) "
        f"under the {p.regime.upper()} regime for a {p.residency.replace('_', ' ')} (age {p.age}) with:\n"
        f"- Normal Taxable Income: {fmt_inr(p.taxable_income, style)}\n"
        f"- STCG u/s 196 (111A): {fmt_inr(p.stcg_sec_196, style)}\n"
        f"- LTCG u/s 198 (112A): {fmt_inr(p.ltcg_sec_198, style)}"
    )


def _f3_heldout_1(p: RebateMarginalReliefInput, style: str) -> str:
    return (
        f"[Edge-Case Relief Check | FY 2026-27 | {p.regime} regime] A {p.residency.replace('_', ' ')} "
        f"aged {p.age} has normal taxable income of {fmt_inr(p.taxable_income, style)}, "
        f"equity STCG (Sec 196) of {fmt_inr(p.stcg_sec_196, style)}, and equity LTCG (Sec 198) of {fmt_inr(p.ltcg_sec_198, style)}. "
        f"Evaluate Section 156 rebate eligibility, marginal relief, surcharge marginal relief, and final tax payable."
    )


# ---------------------------------------------------------------------------
# Family 4 Templates
# ---------------------------------------------------------------------------


def _f4_train_1(p: GstInvoiceInput, style: str) -> str:
    lines = [
        f"  {i}. {item.description} | qty={item.quantity} | unit_price={fmt_inr(item.unit_price, style)} | "
        f"discount={fmt_inr(item.discount, style)} | gst_rate={int(item.gst_rate * 100) if item.gst_rate is not None else 0}% | exempt={item.is_exempt}"
        for i, item in enumerate(p.line_items, start=1)
    ]
    return (
        f"Prepare a GST 2.0 (FY 2026-27) tax invoice from supplier in {p.supplier_state} to buyer in {p.buyer_state}. "
        f"Compute CGST/SGST vs IGST split, total GST (final_tax), and invoice total:\n"
        + "\n".join(lines)
    )


def _f4_heldout_1(p: GstInvoiceInput, style: str) -> str:
    lines = [
        f"- {item.quantity}x {item.description} @ {fmt_inr(item.unit_price, style)} each "
        f"(discount {fmt_inr(item.discount, style)}, GST {'EXEMPT 0%' if item.is_exempt else f'{float(item.gst_rate * 100):g}%'})"
        for item in p.line_items
    ]
    return (
        f"[GST 2.0 Invoice Computation] Supplier state: {p.supplier_state}; Buyer state: {p.buyer_state}.\n"
        f"Line items:\n" + "\n".join(lines) + "\n"
        f"Determine intra-state vs inter-state status, CGST, SGST, IGST, total GST (final_tax), and grand invoice total."
    )


# ---------------------------------------------------------------------------
# Family 5 Templates
# ---------------------------------------------------------------------------


def _f5_train_1(p: MultiStepWordProblemInput, style: str) -> str:
    return (
        f"Solve this FY 2026-27 mixed-income tax word problem under the {p.regime.upper()} regime "
        f"and compute balance tax due:\n"
        f"- Gross Salary: {fmt_inr(p.gross_salary, style)} (Basic+DA: {fmt_inr(p.basic_plus_da, style)})\n"
        f"- Freelance 44ADA Gross Receipts: {fmt_inr(p.freelance_gross_receipts, style)} "
        f"(cash: {fmt_inr(p.freelance_cash_receipts, style)})\n"
        f"- Business 44AD Turnover: digital={fmt_inr(p.business_digital_turnover, style)}, cash={fmt_inr(p.business_cash_turnover, style)}\n"
        f"- FD Interest: {fmt_inr(p.fd_interest, style)}\n"
        f"- Capital Gains: STCG Sec 196={fmt_inr(p.stcg_sec_196, style)}, LTCG Sec 198={fmt_inr(p.ltcg_sec_198, style)}\n"
        f"- Old-Regime Deductions: 80C={fmt_inr(p.sec_123_80c_investments, style)}, 80D={fmt_inr(p.sec_126_80d_self_family, style)}\n"
        f"- Prepaid Taxes: TDS={fmt_inr(p.tds_deducted, style)}, Advance Tax={fmt_inr(p.advance_tax_paid, style)}, TCS={fmt_inr(p.tcs_collected, style)}"
    )


def _f5_heldout_1(p: MultiStepWordProblemInput, style: str) -> str:
    return (
        f"[Multi-Step Tax Filing | FY 2026-27 | {p.regime} regime] A resident taxpayer earned "
        f"salary {fmt_inr(p.gross_salary, style)} (Basic+DA {fmt_inr(p.basic_plus_da, style)}), "
        f"freelance receipts {fmt_inr(p.freelance_gross_receipts, style)} u/s 44ADA (cash {fmt_inr(p.freelance_cash_receipts, style)}), "
        f"44AD business turnover (digital {fmt_inr(p.business_digital_turnover, style)}, cash {fmt_inr(p.business_cash_turnover, style)}), "
        f"FD interest {fmt_inr(p.fd_interest, style)}, STCG u/s 196 {fmt_inr(p.stcg_sec_196, style)}, and LTCG u/s 198 {fmt_inr(p.ltcg_sec_198, style)}. "
        f"Claimed 80C={fmt_inr(p.sec_123_80c_investments, style)}, 80D={fmt_inr(p.sec_126_80d_self_family, style)}. "
        f"Already paid: TDS {fmt_inr(p.tds_deducted, style)}, Advance Tax {fmt_inr(p.advance_tax_paid, style)}, TCS {fmt_inr(p.tcs_collected, style)}. "
        f"Find total tax liability and net balance tax due (final_tax)."
    )


TRAIN_TEMPLATES: dict[TaskFamily, list[PromptTemplate]] = {
    "new_regime_income_tax": [
        PromptTemplate("f1_train_1", "new_regime_income_tax", False, _f1_train_1),
        PromptTemplate("f1_train_2", "new_regime_income_tax", False, _f1_train_2),
    ],
    "regime_comparison": [
        PromptTemplate("f2_train_1", "regime_comparison", False, _f2_train_1),
    ],
    "rebate_marginal_relief": [
        PromptTemplate("f3_train_1", "rebate_marginal_relief", False, _f3_train_1),
    ],
    "gst_invoice": [
        PromptTemplate("f4_train_1", "gst_invoice", False, _f4_train_1),
    ],
    "multi_step_word_problem": [
        PromptTemplate("f5_train_1", "multi_step_word_problem", False, _f5_train_1),
    ],
}

HELDOUT_TEMPLATES: dict[TaskFamily, list[PromptTemplate]] = {
    "new_regime_income_tax": [
        PromptTemplate("f1_heldout_1", "new_regime_income_tax", True, _f1_heldout_1),
        PromptTemplate("f1_heldout_2", "new_regime_income_tax", True, _f1_heldout_2),
    ],
    "regime_comparison": [
        PromptTemplate("f2_heldout_1", "regime_comparison", True, _f2_heldout_1),
    ],
    "rebate_marginal_relief": [
        PromptTemplate("f3_heldout_1", "rebate_marginal_relief", True, _f3_heldout_1),
    ],
    "gst_invoice": [
        PromptTemplate("f4_heldout_1", "gst_invoice", True, _f4_heldout_1),
    ],
    "multi_step_word_problem": [
        PromptTemplate("f5_heldout_1", "multi_step_word_problem", True, _f5_heldout_1),
    ],
}


def render_prompt(
    task_family: TaskFamily,
    profile: BaseModel,
    rng: random.Random,
    *,
    use_heldout_templates: bool,
) -> tuple[str, str]:
    """Render a prompt using strictly train or held-out templates."""
    pool = HELDOUT_TEMPLATES[task_family] if use_heldout_templates else TRAIN_TEMPLATES[task_family]
    template = rng.choice(pool)
    style = rng.choice(["symbol", "rs", "plain"])
    return template.template_id, template.render(profile, style)
