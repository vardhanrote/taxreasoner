"""Tests for Family 3: Section 156 (87A) rebate and surcharge marginal relief."""

from __future__ import annotations

from decimal import Decimal

from taxcalc import RebateMarginalReliefInput, calculate_rebate_and_marginal_relief


def test_new_regime_exact_12_lakh_gets_full_60k_rebate() -> None:
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("1200000"), regime="new")
    )
    assert res.slab_tax_before_rebate == Decimal("60000.00")
    assert res.rebate_applied == Decimal("60000.00")
    assert res.rebate_marginal_relief == Decimal("0.00")
    assert res.final_tax == Decimal("0.00")


def test_new_regime_12_lakh_one_rupee_marginal_relief() -> None:
    # Taxable 12,00,001: slab tax = 60,000.15; excess = 1.00 => tax before cess = 1.00; cess = 0.04
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("1200001"), regime="new")
    )
    assert res.tax_before_cess == Decimal("1.00")
    assert res.health_and_education_cess == Decimal("0.04")
    assert res.final_tax == Decimal("1.04")


def test_new_regime_12_lakh_10k_marginal_relief() -> None:
    # Taxable 12,10,000 -> slab tax 61,500; excess = 10,000; relief = 51,500; final = 10,400
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("1210000"), regime="new")
    )
    assert res.slab_tax_before_rebate == Decimal("61500.00")
    assert res.rebate_marginal_relief == Decimal("51500.00")
    assert res.tax_before_cess == Decimal("10000.00")
    assert res.final_tax == Decimal("10400.00")


def test_new_regime_12_lakh_70k_still_receives_marginal_relief() -> None:
    # Taxable 12,70,000 -> slab tax 60,000 + 70,000*15% = 70,500 > excess 70,000
    # Relief = 500; tax before cess = 70,000; final = 72,800
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("1270000"), regime="new")
    )
    assert res.rebate_marginal_relief == Decimal("500.00")
    assert res.tax_before_cess == Decimal("70000.00")
    assert res.final_tax == Decimal("72800.00")


def test_new_regime_12_lakh_75k_taxable_income_marginal_relief_exhausted() -> None:
    # Taxable 12,75,000 (not salary!) -> slab tax = 60,000 + 75,000*15% = 71,250 < 75,000 excess
    # No marginal relief => 71,250 * 1.04 = 74,100
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("1275000"), regime="new")
    )
    assert res.rebate_marginal_relief == Decimal("0.00")
    assert res.tax_before_cess == Decimal("71250.00")
    assert res.final_tax == Decimal("74100.00")


def test_new_regime_rebate_excludes_stcg_196_and_ltcg_198() -> None:
    # Normal 8L (slab tax 20k, rebated) + LTCG 198 = 3.25L (taxable 2L @ 12.5% = 25k)
    # Total income = 11.25L <= 12L, so Sec 156 rebate covers normal 20k, but NOT 25k LTCG!
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(
            taxable_income=Decimal("800000"),
            ltcg_sec_198=Decimal("325000"),
            regime="new",
        )
    )
    assert res.rebate_applied == Decimal("20000.00")
    assert res.special_rate_tax == Decimal("25000.00")
    assert res.tax_before_cess == Decimal("25000.00")
    assert res.final_tax == Decimal("26000.00")


def test_old_regime_5_lakh_rebate_and_no_marginal_relief_at_5_10_lakh() -> None:
    res_at_5l = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("500000"), regime="old")
    )
    assert res_at_5l.rebate_applied == Decimal("12500.00")
    assert res_at_5l.final_tax == Decimal("0.00")

    # At 5,10,000 in Old Regime: slab tax = 12,500 + 10,000*20% = 14,500 (NO marginal relief!)
    res_above = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("510000"), regime="old")
    )
    assert res_above.rebate_applied == Decimal("0.00")
    assert res_above.rebate_marginal_relief == Decimal("0.00")
    assert res_above.final_tax == Decimal("15080.00")


def test_surcharge_marginal_relief_at_51_lakh_new_regime() -> None:
    # At 51L: slab tax 11.1L + 10% surcharge 1.11L = 12.21L
    # At 50L: slab tax 10.8L; max = 10.8L + 1L = 11.8L => relief = 41k, surcharge = 70k
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("5100000"), regime="new")
    )
    assert res.surcharge_threshold_applied == Decimal("5000000")
    assert res.surcharge_marginal_relief == Decimal("41000.00")
    assert res.surcharge_after_relief == Decimal("70000.00")
    assert res.final_tax == Decimal("1227200.00")


def test_surcharge_marginal_relief_at_1_crore_1_lakh_new_regime() -> None:
    # At 1.01 Cr: slab tax = 3L + 77L*30% = 26,10,000; 15% surcharge = 3,91,500 => 30,01,500
    # At 1.00 Cr: slab tax = 25,80,000; 10% surcharge = 2,58,000 => 28,38,000
    # Max allowed = 28,38,000 + 1,00,000 = 29,38,000 => marginal relief = 63,500
    # Surcharge after relief = 3,28,000; cess 4% of 29,38,000 = 1,17,520 => 30,55,520
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("10100000"), regime="new")
    )
    assert res.surcharge_threshold_applied == Decimal("10000000")
    assert res.surcharge_rate == Decimal("0.15")
    assert res.surcharge_marginal_relief == Decimal("63500.00")
    assert res.surcharge_after_relief == Decimal("328000.00")
    assert res.final_tax == Decimal("3055520.00")


def test_old_regime_5_crore_1_lakh_surcharge_37pct_with_marginal_relief() -> None:
    # Old regime (<60): at 5.01 Cr: slab tax = 1,12,500 + (4.91Cr)*30% = 1,48,42,500
    # 37% surcharge = 54,91,725 => total = 2,03,34,225
    # At 5.00 Cr: slab tax = 1,48,12,500; 25% surcharge = 37,03,125 => 1,85,15,625
    # Max allowed = 1,85,15,625 + 1,00,000 = 1,86,15,625 => relief = 17,18,600
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(taxable_income=Decimal("50100000"), regime="old")
    )
    assert res.surcharge_rate == Decimal("0.37")
    assert res.surcharge_marginal_relief == Decimal("1718600.00")
    assert res.tax_before_cess == Decimal("18615625.00")


def test_surcharge_capped_at_15pct_on_capital_gains_above_2_crore() -> None:
    # Normal income 2.5 Cr (surcharge 25%) + LTCG 198 1.0125 Cr (taxable 1 Cr @ 12.5% = 12.5L, surcharge capped at 15%!)
    # Normal slab tax on 2.5 Cr: 3L + 2.26Cr*30% = 70,80,000; 25% surcharge = 17,70,000
    # Special tax on LTCG: 12,50,000; 15% capped surcharge = 1,87,500
    # Total surcharge = 19,57,500 (marginal relief check at 2 Cr won't trigger at 3.51 Cr)
    res = calculate_rebate_and_marginal_relief(
        RebateMarginalReliefInput(
            taxable_income=Decimal("25000000"),
            ltcg_sec_198=Decimal("10125000"),
            regime="new",
        )
    )
    assert res.surcharge_rate == Decimal("0.25")
    assert res.surcharge_before_relief == Decimal("1957500.00")
    assert res.surcharge_marginal_relief == Decimal("0.00")
    assert res.surcharge_after_relief == Decimal("1957500.00")
