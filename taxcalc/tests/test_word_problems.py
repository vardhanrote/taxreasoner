"""Tests for Family 5: Multi-step mixed-income word problems."""

from __future__ import annotations

from decimal import Decimal

import pytest

from taxcalc import MultiStepWordProblemInput, calculate_word_problem


def test_word_problem_freelancer_44ada_plus_ltcg_and_advance_tax() -> None:
    # Freelance 30L u/s 44ADA -> 15L; FD 1L => Normal 16L (slab tax 1.2L)
    # LTCG 198 = 3.25L -> taxable 2L @ 12.5% = 25k => Before cess 1.45L; Cess 5.8k => 1,50,800
    # Prepaid: TDS 60k + Advance 50k = 1.1L => Balance due = 40,800
    res = calculate_word_problem(
        MultiStepWordProblemInput(
            regime="new",
            freelance_gross_receipts=Decimal("3000000"),
            freelance_presumptive_44ada=True,
            fd_interest=Decimal("100000"),
            ltcg_sec_198=Decimal("325000"),
            tds_deducted=Decimal("60000"),
            advance_tax_paid=Decimal("50000"),
        )
    )
    assert res.income_heads["freelance_taxable"] == Decimal("1500000.00")
    assert res.total_deductions_and_exemptions == Decimal("0.00")
    assert res.total_tax_liability == Decimal("150800.00")
    assert res.balance_tax_due == Decimal("40800.00")
    assert res.refund_due == Decimal("0.00")
    assert res.final_tax == Decimal("40800.00")


def test_word_problem_44ada_low_cash_allows_up_to_75_lakh_and_rejects_high_cash() -> None:
    # 70L receipts with 2L cash (2.86% <= 5%) -> valid, 50% = 35L
    ok = calculate_word_problem(
        MultiStepWordProblemInput(
            freelance_gross_receipts=Decimal("7000000"),
            freelance_cash_receipts=Decimal("200000"),
            freelance_presumptive_44ada=True,
        )
    )
    assert ok.income_heads["freelance_taxable"] == Decimal("3500000.00")

    # 70L receipts with 10L cash (>5%) -> exceeds 50L standard 44ADA limit
    with pytest.raises(ValueError, match="Section 44ADA"):
        calculate_word_problem(
            MultiStepWordProblemInput(
                freelance_gross_receipts=Decimal("7000000"),
                freelance_cash_receipts=Decimal("1000000"),
                freelance_presumptive_44ada=True,
            )
        )


def test_word_problem_freelancer_actual_expenses_mode() -> None:
    res = calculate_word_problem(
        MultiStepWordProblemInput(
            freelance_gross_receipts=Decimal("4000000"),
            freelance_presumptive_44ada=False,
            freelance_actual_expenses=Decimal("2600000"),
        )
    )
    assert res.income_heads["freelance_taxable"] == Decimal("1400000.00")
    # 14L normal income in New Regime -> 60k + 2L*15% = 90k + 4% = 93,600
    assert res.total_tax_liability == Decimal("93600.00")


def test_word_problem_44ad_business_digital_and_cash_split_plus_salary() -> None:
    # Digital turnover 2 Cr @ 6% = 12L; Cash turnover 5L @ 8% = 40k (cash ratio 5L/2.05Cr = 2.44% <= 5% -> 3Cr limit)
    # Salary 8.75L - 75k std ded = 8L => Total normal taxable = 20.4L
    res = calculate_word_problem(
        MultiStepWordProblemInput(
            gross_salary=Decimal("875000"),
            business_digital_turnover=Decimal("20000000"),
            business_cash_turnover=Decimal("500000"),
            business_presumptive_44ad=True,
        )
    )
    assert res.income_heads["business_taxable"] == Decimal("1240000.00")
    assert res.taxable_normal_income == Decimal("2040000.00")
    # Slab tax on 20.4L: 2L + 40k*25% = 2,10,000; Cess 8,400 => 2,18,400
    assert res.total_tax_liability == Decimal("218400.00")


def test_word_problem_overpaid_tds_results_in_refund_due() -> None:
    res = calculate_word_problem(
        MultiStepWordProblemInput(
            gross_salary=Decimal("1000000"),
            tds_deducted=Decimal("50000"),
            advance_tax_paid=Decimal("10000"),
        )
    )
    assert res.total_tax_liability == Decimal("0.00")
    assert res.balance_tax_due == Decimal("0.00")
    assert res.refund_due == Decimal("60000.00")
    assert res.net_tax_position == Decimal("-60000.00")
    assert res.final_tax == Decimal("0.00")


def test_word_problem_old_regime_mixed_income_with_stcg_and_tcs() -> None:
    # Old regime: Salary 12L + Freelance 10L (50% = 5L) = 17L
    # Deductions: Std ded 50k + 80C 1.5L + 80D 25k = 2.25L => Normal taxable = 14.75L
    # Old slab tax on 14.75L: 1,12,500 + 4.75L*30% = 1,12,500 + 1,42,500 = 2,55,000
    # STCG 196 = 1L @ 20% = 20,000 => Before cess = 2,75,000; Cess 11,000 => 2,86,000
    # Prepaid: TDS 1L + TCS 10k + Advance 50k = 1.6L => Balance due = 1,26,000
    res = calculate_word_problem(
        MultiStepWordProblemInput(
            regime="old",
            gross_salary=Decimal("1200000"),
            freelance_gross_receipts=Decimal("1000000"),
            sec_123_80c_investments=Decimal("150000"),
            sec_126_80d_self_family=Decimal("25000"),
            stcg_sec_196=Decimal("100000"),
            tds_deducted=Decimal("100000"),
            tcs_collected=Decimal("10000"),
            advance_tax_paid=Decimal("50000"),
        )
    )
    assert res.taxable_normal_income == Decimal("1475000.00")
    assert res.slab_tax == Decimal("255000.00")
    assert res.special_rate_tax == Decimal("20000.00")
    assert res.total_tax_liability == Decimal("286000.00")
    assert res.balance_tax_due == Decimal("126000.00")
    assert res.final_tax == Decimal("126000.00")
