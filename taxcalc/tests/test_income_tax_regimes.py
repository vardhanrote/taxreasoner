"""Tests for Family 1 (New Regime Income Tax) & Family 2 (Old vs New Regime Choice)."""

from __future__ import annotations

from decimal import Decimal

from taxcalc import (
    NewRegimeIncomeTaxInput,
    RegimeComparisonInput,
    calculate_new_regime_tax,
    compare_regimes,
)


# ---------------------------------------------------------------------------
# Family 1: Income tax, new regime
# ---------------------------------------------------------------------------


def test_new_regime_zero_income_returns_zero() -> None:
    res = calculate_new_regime_tax(NewRegimeIncomeTaxInput())
    assert res.gross_total_income == Decimal("0.00")
    assert res.final_tax == Decimal("0.00")
    assert res.effective_tax_rate == Decimal("0.00")


def test_new_regime_salaried_effective_zero_at_12_75_lakh() -> None:
    res = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("1275000")))
    assert res.standard_deduction == Decimal("75000.00")
    assert res.taxable_income == Decimal("1200000.00")
    assert res.slab_tax == Decimal("60000.00")
    assert res.rebate_sec_156 == Decimal("60000.00")
    assert res.final_tax == Decimal("0.00")


def test_new_regime_salary_plus_fd_and_14pct_nps_cap() -> None:
    # Salary 20L + FD 1L = GTI 21L; Basic+DA 10L -> NPS capped at 14% = 1.4L
    # Deductions = 75k + 1.4L = 2.15L; Taxable = 18.85L
    # Tax = 0 + 20k + 40k + 60k + 57k = 1,77,000; Cess 4% = 7,080 => 1,84,080
    res = calculate_new_regime_tax(
        NewRegimeIncomeTaxInput(
            gross_salary=Decimal("2000000"),
            basic_plus_da=Decimal("1000000"),
            employer_nps_contribution=Decimal("160000"),
            fd_interest=Decimal("100000"),
        )
    )
    assert res.employer_nps_deduction == Decimal("140000.00")
    assert res.taxable_income == Decimal("1885000.00")
    assert res.slab_tax == Decimal("177000.00")
    assert res.health_and_education_cess == Decimal("7080.00")
    assert res.final_tax == Decimal("184080.00")


def test_new_regime_family_pension_one_third_and_25k_cap() -> None:
    # Family pension 60,000 -> 1/3 = 20,000 (< 25,000 cap)
    res_low = calculate_new_regime_tax(
        NewRegimeIncomeTaxInput(
            family_pension=Decimal("60000"),
            other_income=Decimal("1500000"),
        )
    )
    assert res_low.family_pension_deduction == Decimal("20000.00")
    assert res_low.taxable_income == Decimal("1540000.00")

    # Family pension 1,20,000 -> 1/3 = 40,000 -> capped at 25,000
    res_high = calculate_new_regime_tax(
        NewRegimeIncomeTaxInput(
            family_pension=Decimal("120000"),
            other_income=Decimal("1500000"),
        )
    )
    assert res_high.family_pension_deduction == Decimal("25000.00")
    assert res_high.taxable_income == Decimal("1595000.00")


def test_new_regime_non_resident_gets_no_section_156_rebate() -> None:
    # Taxable = 10,00,000 -> slab tax = 20k + 20k = 40,000; NR gets no rebate => 41,600
    res = calculate_new_regime_tax(
        NewRegimeIncomeTaxInput(
            other_income=Decimal("1000000"),
            residency="non_resident",
        )
    )
    assert res.rebate_sec_156 == Decimal("0.00")
    assert res.slab_tax == Decimal("40000.00")
    assert res.final_tax == Decimal("41600.00")


def test_new_regime_all_seven_slabs_above_24_lakh() -> None:
    # Salary 30,75,000 -> taxable 30,00,000
    # Slabs: 0 + 20k + 40k + 60k + 80k + 100k + (6L*30%=180k) = 4,80,000
    # Cess 4% = 19,200 => 4,99,200
    res = calculate_new_regime_tax(NewRegimeIncomeTaxInput(gross_salary=Decimal("3075000")))
    assert res.taxable_income == Decimal("3000000.00")
    assert res.slab_tax == Decimal("480000.00")
    assert res.final_tax == Decimal("499200.00")


def test_new_regime_ultra_high_income_surcharge_capped_at_25pct() -> None:
    # Taxable income 6,00,00,000 (6 Cr): New Regime max surcharge is 25% (not 37%)
    # Slab tax: 3,00,000 + (6,00,00,000 - 24,00,000)*0.30 = 3,00,000 + 1,72,80,000 = 1,75,80,000
    # Surcharge 25% = 43,95,000 => Tax+Surcharge = 2,19,75,000 => Cess 4% = 8,79,000 => 2,28,54,000
    res = calculate_new_regime_tax(NewRegimeIncomeTaxInput(other_income=Decimal("60000000")))
    assert res.surcharge_rate == Decimal("0.25")
    assert res.surcharge == Decimal("4395000.00")
    assert res.final_tax == Decimal("22854000.00")


# ---------------------------------------------------------------------------
# Family 2: Old vs New regime choice
# ---------------------------------------------------------------------------


def test_regime_comparison_old_wins_with_rule279_bengaluru_metro_hra() -> None:
    res = compare_regimes(
        RegimeComparisonInput(
            gross_salary=Decimal("1800000"),
            basic_plus_da=Decimal("900000"),
            hra_received=Decimal("450000"),
            actual_rent_paid=Decimal("480000"),
            city="Bengaluru",
            home_loan_interest_self_occupied=Decimal("200000"),
            sec_123_80c_investments=Decimal("150000"),
            sec_124_80ccd1b_nps_self=Decimal("50000"),
            sec_126_80d_self_family=Decimal("25000"),
            sec_126_80d_parents=Decimal("50000"),
            parents_senior_citizen=True,
        )
    )
    assert res.old_regime_result.hra_exemption == Decimal("390000.00")
    assert res.recommended_regime == "old"
    assert res.final_tax == res.old_regime_result.final_tax
    assert res.tax_savings == res.new_regime_result.final_tax - res.old_regime_result.final_tax


def test_regime_comparison_non_metro_uses_40pct_hra_limit() -> None:
    # Jaipur is non-metro (40%): Basic+DA 10L, HRA received 4.5L, Rent paid 6L
    # min(4.5L, 6L - 1L = 5L, 40% of 10L = 4L) = 4,00,000
    res = compare_regimes(
        RegimeComparisonInput(
            gross_salary=Decimal("1600000"),
            basic_plus_da=Decimal("1000000"),
            hra_received=Decimal("450000"),
            actual_rent_paid=Decimal("600000"),
            city="Jaipur",
        )
    )
    assert res.old_regime_result.hra_exemption == Decimal("400000.00")


def test_regime_comparison_old_senior_citizen_60_to_79_and_sec_153() -> None:
    # Age 68 resident: Pension 6L, FD interest 60k -> GTI 6.6L
    # Old: Std ded 50k, Sec 153 (80TTB) 50k => Taxable = 5.6L
    # Old 60-79 slabs: 0-3L:0, 3-5L: 10k, 5-5.6L: 12k => 22k + 4% = 22,880
    # New: Std ded 75k => Taxable = 5.85L <= 12L -> Rebate covers all => 0
    res = compare_regimes(
        RegimeComparisonInput(
            pension=Decimal("600000"),
            fd_interest=Decimal("60000"),
            age=68,
        )
    )
    assert res.old_regime_result.sec_153_deposit_interest_deduction == Decimal("50000.00")
    assert res.old_regime_result.slab_tax == Decimal("22000.00")
    assert res.old_regime_result.final_tax == Decimal("22880.00")
    assert res.new_regime_result.final_tax == Decimal("0.00")
    assert res.recommended_regime == "new"


def test_regime_comparison_old_super_senior_80_plus_slabs() -> None:
    # Age 82 resident: Pension 10L -> Old std ded 50k => Taxable 9.5L
    # Super senior slabs: 0-5L: 0, 5-9.5L: 4.5L * 20% = 90,000 + 4% = 93,600
    res = compare_regimes(
        RegimeComparisonInput(
            pension=Decimal("1000000"),
            age=82,
        )
    )
    assert res.old_regime_result.slab_tax == Decimal("90000.00")
    assert res.old_regime_result.final_tax == Decimal("93600.00")


def test_regime_comparison_private_nps_cap_differs_old_10pct_vs_new_14pct() -> None:
    res = compare_regimes(
        RegimeComparisonInput(
            gross_salary=Decimal("2000000"),
            basic_plus_da=Decimal("1000000"),
            employer_nps_contribution=Decimal("140000"),
            employer_type="private_sector",
        )
    )
    assert res.new_regime_result.employer_nps_deduction == Decimal("140000.00")
    assert res.old_regime_result.employer_nps_deduction == Decimal("100000.00")


def test_regime_comparison_equal_when_both_zero() -> None:
    res = compare_regimes(RegimeComparisonInput(gross_salary=Decimal("300000")))
    assert res.new_regime_result.final_tax == Decimal("0.00")
    assert res.old_regime_result.final_tax == Decimal("0.00")
    assert res.recommended_regime == "equal"
    assert res.tax_savings == Decimal("0.00")
