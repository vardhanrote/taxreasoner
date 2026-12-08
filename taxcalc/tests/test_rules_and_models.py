"""Tests for YAML rule loading, citations, schema validation, and solve_task."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from taxcalc import (
    GstInvoiceInput,
    GstLineItemInput,
    MultiStepWordProblemInput,
    NewRegimeIncomeTaxInput,
    RegimeComparisonInput,
    load_rules,
    solve_task,
)


def test_load_rules_metadata_and_citations() -> None:
    rules = load_rules("2026-27")
    assert rules.metadata.financial_year == "2026-27"
    assert rules.metadata.tax_year == "2026-27"
    assert rules.metadata.assessment_year == "2027-28"
    sources = rules.get_source_map()
    assert {"IT_ACT_2025", "FINANCE_ACT_2026", "GST_COUNCIL_56", "GST_COUNCIL_57"} <= set(sources)


def test_load_rules_missing_year_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_rules("2099-00")


def test_validation_rejects_nps_without_basic_plus_da() -> None:
    with pytest.raises(ValidationError):
        NewRegimeIncomeTaxInput(
            gross_salary=Decimal("1500000"),
            employer_nps_contribution=Decimal("50000"),
        )


def test_validation_rejects_hra_without_basic_plus_da() -> None:
    with pytest.raises(ValidationError):
        RegimeComparisonInput(
            gross_salary=Decimal("1200000"),
            hra_received=Decimal("200000"),
            actual_rent_paid=Decimal("240000"),
        )


def test_validation_rejects_gst_discount_exceeding_gross_and_missing_rate() -> None:
    with pytest.raises(ValidationError):
        GstLineItemInput(
            description="Item A",
            quantity=Decimal("2"),
            unit_price=Decimal("100"),
            discount=Decimal("250"),
            gst_rate=Decimal("0.18"),
        )
    with pytest.raises(ValidationError):
        GstLineItemInput(
            description="Item B",
            unit_price=Decimal("100"),
            is_exempt=False,
        )


def test_validation_rejects_word_problem_cash_and_turnover_mismatch() -> None:
    with pytest.raises(ValidationError):
        MultiStepWordProblemInput(
            freelance_gross_receipts=Decimal("1000000"),
            freelance_cash_receipts=Decimal("1200000"),
        )
    with pytest.raises(ValidationError):
        MultiStepWordProblemInput(
            business_turnover=Decimal("5000000"),
            business_digital_turnover=Decimal("3000000"),
            business_cash_turnover=Decimal("1000000"),
        )


def test_solve_task_dispatcher_supports_all_five_families() -> None:
    r1 = solve_task("new_regime_income_tax", {"gross_salary": 1500000})
    r2 = solve_task("regime_comparison", {"gross_salary": 1500000, "basic_plus_da": 750000})
    r3 = solve_task("rebate_marginal_relief", {"taxable_income": 1210000})
    r4 = solve_task(
        "gst_invoice",
        GstInvoiceInput(
            supplier_state="Delhi",
            buyer_state="Delhi",
            line_items=[GstLineItemInput(description="Book", unit_price=Decimal("500"), is_exempt=True)],
        ),
    )
    r5 = solve_task("multi_step_word_problem", {"freelance_gross_receipts": 2000000})

    assert r1.final_tax == Decimal("97500.00")
    assert r2.recommended_regime == "new"
    assert r3.final_tax == Decimal("10400.00")
    assert r4.final_tax == Decimal("0.00")
    assert r5.final_tax == Decimal("0.00")


def test_solve_task_rejects_unknown_family() -> None:
    with pytest.raises(ValueError, match="Unsupported task family"):
        solve_task("unknown_family", {})  # type: ignore[arg-type]
