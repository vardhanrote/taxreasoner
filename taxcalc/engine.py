"""Shared deterministic calculation primitives for TaxReasoner."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from taxcalc.loader import SurchargeRule, TaxRules, TaxSlabRule
from taxcalc.models import (
    CalculationStep,
    RegimeTaxSummary,
    ResidencyStatus,
    SlabTaxBreakdown,
    TaxRegime,
)

ZERO = Decimal("0.00")
TWO_PLACES = Decimal("0.01")

CITY_ALIASES = {
    "bangalore": "bengaluru",
    "calcutta": "kolkata",
    "madras": "chennai",
    "bombay": "mumbai",
    "new delhi": "delhi",
}


def round_money(value: Decimal) -> Decimal:
    """Round a monetary amount to 2 decimal places using standard half-up rounding."""
    return value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


class StepRecorder:
    """Sequential audit-step builder for deterministic tax calculations."""

    def __init__(self) -> None:
        self._steps: list[CalculationStep] = []

    def add(
        self,
        name: str,
        description: str,
        result: Any,
        *,
        formula: str | None = None,
        inputs: dict[str, Any] | None = None,
        citation: str | None = None,
    ) -> None:
        self._steps.append(
            CalculationStep(
                step_number=len(self._steps) + 1,
                name=name,
                description=description,
                formula=formula,
                inputs=inputs or {},
                result=result,
                citation=citation,
            )
        )

    @property
    def steps(self) -> list[CalculationStep]:
        return list(self._steps)


def resolve_age_group(age: int, residency: ResidencyStatus) -> str:
    """Select the Old Regime age bracket; non-residents always use below_60."""
    if residency != "resident_individual" or age < 60:
        return "below_60"
    if age < 80:
        return "senior_60_to_79"
    return "super_senior_80_plus"


def is_metro_city(city: str, metro_cities: list[str]) -> bool:
    """Check whether a city qualifies for the 50% HRA metro rate under Rule 279."""
    normalized = city.strip().casefold()
    normalized = CITY_ALIASES.get(normalized, normalized)
    allowed = {c.strip().casefold() for c in metro_cities}
    return normalized in allowed


def compute_hra_exemption(
    *,
    hra_received: Decimal,
    actual_rent_paid: Decimal,
    basic_plus_da: Decimal,
    city: str,
    is_metro_override: bool | None,
    rules: TaxRules,
) -> tuple[Decimal, bool]:
    """Compute Old Regime HRA exemption as least of the 3 Rule 279 limits."""
    hra_rule = rules.income_tax.old_regime.deductions.hra_exemption
    metro = (
        is_metro_override
        if is_metro_override is not None
        else is_metro_city(city, hra_rule.metro_cities)
    )
    if hra_received <= 0 or actual_rent_paid <= 0 or basic_plus_da <= 0:
        return ZERO, metro

    pct_rate = hra_rule.metro_rate if metro else hra_rule.non_metro_rate
    limit_rent = max(Decimal("0"), actual_rent_paid - hra_rule.salary_excess_rent_rate * basic_plus_da)
    limit_salary_pct = pct_rate * basic_plus_da
    exempt = min(hra_received, limit_rent, limit_salary_pct)
    return round_money(max(Decimal("0"), exempt)), metro


def compute_slab_tax(
    taxable_income: Decimal,
    slabs: list[TaxSlabRule],
) -> tuple[Decimal, list[SlabTaxBreakdown]]:
    """Compute progressive slab tax and per-slab breakdown."""
    income = max(Decimal("0"), taxable_income)
    breakdown: list[SlabTaxBreakdown] = []
    total_tax = Decimal("0")

    for slab in slabs:
        if income <= slab.min_income:
            taxable_in_slab = Decimal("0")
        elif slab.max_income is None:
            taxable_in_slab = income - slab.min_income
        else:
            taxable_in_slab = min(income, slab.max_income) - slab.min_income

        taxable_in_slab = round_money(max(Decimal("0"), taxable_in_slab))
        tax_in_slab = round_money(taxable_in_slab * slab.rate)
        total_tax += tax_in_slab
        breakdown.append(
            SlabTaxBreakdown(
                min_income=slab.min_income,
                max_income=slab.max_income,
                rate=slab.rate,
                taxable_amount_in_slab=taxable_in_slab,
                tax_in_slab=tax_in_slab,
            )
        )

    return round_money(total_tax), breakdown


def compute_special_rate_tax(
    *,
    stcg_sec_196: Decimal,
    ltcg_sec_198: Decimal,
    rules: TaxRules,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute tax on equity STCG u/s 196 and LTCG u/s 198 (after exemption).

    Returns (taxable_stcg_196, taxable_ltcg_198, special_rate_tax).
    """
    cg_rules = rules.income_tax.capital_gains
    taxable_stcg = round_money(max(Decimal("0"), stcg_sec_196))
    ltcg_exemption = cg_rules.ltcg_listed_equity_stt.annual_exemption
    taxable_ltcg = round_money(max(Decimal("0"), ltcg_sec_198 - ltcg_exemption))

    stcg_tax = round_money(taxable_stcg * cg_rules.stcg_listed_equity_stt.rate)
    ltcg_tax = round_money(taxable_ltcg * cg_rules.ltcg_listed_equity_stt.rate)
    return taxable_stcg, taxable_ltcg, round_money(stcg_tax + ltcg_tax)


def _select_surcharge_tier(
    total_taxable_income: Decimal,
    surcharge_rule: SurchargeRule,
) -> TaxSlabRule:
    for tier in surcharge_rule.tiers:
        if tier.max_income is None:
            if total_taxable_income > tier.min_income:
                return tier
        elif tier.min_income == 0 and total_taxable_income <= tier.max_income:
            return tier
        elif tier.min_income < total_taxable_income <= tier.max_income:
            return tier
    return surcharge_rule.tiers[0]


def _raw_tax_and_surcharge(
    *,
    normal_income: Decimal,
    stcg_196: Decimal,
    ltcg_198_gross: Decimal,
    slabs: list[TaxSlabRule],
    surcharge_rule: SurchargeRule,
    rules: TaxRules,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Return (slab_tax, special_tax, surcharge_rate, surcharge_amount) without relief."""
    slab_tax, _ = compute_slab_tax(normal_income, slabs)
    _, _, special_tax = compute_special_rate_tax(
        stcg_sec_196=stcg_196,
        ltcg_sec_198=ltcg_198_gross,
        rules=rules,
    )
    total_income = normal_income + stcg_196 + ltcg_198_gross
    tier = _select_surcharge_tier(total_income, surcharge_rule)
    surcharge_normal = round_money(slab_tax * tier.rate)
    special_surcharge_rate = min(tier.rate, surcharge_rule.special_rate_cap)
    surcharge_special = round_money(special_tax * special_surcharge_rate)
    return slab_tax, special_tax, tier.rate, round_money(surcharge_normal + surcharge_special)


def _trim_income_to_threshold(
    *,
    normal_income: Decimal,
    stcg_196: Decimal,
    ltcg_198_gross: Decimal,
    threshold: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    """Reduce total income to threshold T by trimming normal income first, then STCG, then LTCG."""
    total = normal_income + stcg_196 + ltcg_198_gross
    excess = max(Decimal("0"), total - threshold)

    reduce_normal = min(normal_income, excess)
    rem = excess - reduce_normal
    reduce_stcg = min(stcg_196, rem)
    rem -= reduce_stcg
    reduce_ltcg = min(ltcg_198_gross, rem)

    return (
        normal_income - reduce_normal,
        stcg_196 - reduce_stcg,
        ltcg_198_gross - reduce_ltcg,
    )


@dataclass(frozen=True)
class CoreTaxResult:
    """Complete deterministic core tax computation across slabs, rebate, surcharge, cess."""

    slab_breakdown: list[SlabTaxBreakdown]
    slab_tax_before_rebate: Decimal
    taxable_stcg_196: Decimal
    taxable_ltcg_198: Decimal
    special_rate_tax: Decimal
    rebate_applied: Decimal
    rebate_marginal_relief: Decimal
    tax_after_rebate_and_relief: Decimal
    surcharge_threshold_applied: Decimal | None
    surcharge_rate: Decimal
    surcharge_before_relief: Decimal
    surcharge_marginal_relief: Decimal
    surcharge_after_relief: Decimal
    tax_before_cess: Decimal
    health_and_education_cess: Decimal
    final_tax: Decimal


def compute_core_income_tax(
    *,
    normal_taxable_income: Decimal,
    stcg_sec_196: Decimal = Decimal("0"),
    ltcg_sec_198: Decimal = Decimal("0"),
    regime: TaxRegime,
    age: int,
    residency: ResidencyStatus,
    rules: TaxRules,
) -> CoreTaxResult:
    """Run slab tax, Section 156 rebate/marginal relief, surcharge/marginal relief, and cess."""
    normal_income = round_money(max(Decimal("0"), normal_taxable_income))
    stcg_gross = round_money(max(Decimal("0"), stcg_sec_196))
    ltcg_gross = round_money(max(Decimal("0"), ltcg_sec_198))
    total_income = normal_income + stcg_gross + ltcg_gross

    if regime == "new":
        regime_rule = rules.income_tax.new_regime
        slabs = regime_rule.slabs
        rebate_rule = regime_rule.rebate
        surcharge_rule = regime_rule.surcharge
    else:
        regime_rule = rules.income_tax.old_regime
        age_group = resolve_age_group(age, residency)
        slabs = regime_rule.slabs_by_age[age_group].slabs
        rebate_rule = regime_rule.rebate
        surcharge_rule = regime_rule.surcharge

    slab_tax, slab_breakdown = compute_slab_tax(normal_income, slabs)
    taxable_stcg, taxable_ltcg, special_tax = compute_special_rate_tax(
        stcg_sec_196=stcg_gross,
        ltcg_sec_198=ltcg_gross,
        rules=rules,
    )

    # Section 156 (87A) rebate & New Regime marginal relief above Rs. 12,00,000
    rebate_applied = ZERO
    rebate_marginal_relief = ZERO
    eligible_for_rebate = residency in rebate_rule.eligible_residency

    if eligible_for_rebate and total_income <= rebate_rule.max_taxable_income:
        if regime == "new" and rebate_rule.excludes_special_rate_income:
            rebate_applied = round_money(min(slab_tax, rebate_rule.max_rebate_amount))
        else:
            rebate_applied = round_money(min(slab_tax + special_tax, rebate_rule.max_rebate_amount))
    elif (
        eligible_for_rebate
        and rebate_rule.marginal_relief
        and total_income > rebate_rule.max_taxable_income
    ):
        excess_over_limit = total_income - rebate_rule.max_taxable_income
        if slab_tax > excess_over_limit:
            rebate_marginal_relief = round_money(slab_tax - excess_over_limit)

    if regime == "new" and rebate_rule.excludes_special_rate_income:
        normal_tax_after_relief = round_money(max(ZERO, slab_tax - rebate_applied - rebate_marginal_relief))
        tax_after_rebate_and_relief = round_money(normal_tax_after_relief + special_tax)
    else:
        combined = slab_tax + special_tax
        tax_after_rebate_and_relief = round_money(max(ZERO, combined - rebate_applied - rebate_marginal_relief))
        # Apportion normal tax vs special tax for surcharge tiering
        normal_tax_after_relief = round_money(max(ZERO, tax_after_rebate_and_relief - special_tax))

    # Surcharge and surcharge marginal relief
    tier = _select_surcharge_tier(total_income, surcharge_rule)
    surcharge_rate = tier.rate
    surcharge_threshold_applied: Decimal | None = tier.min_income if tier.min_income > 0 else None

    if surcharge_rate > 0:
        surcharge_normal = round_money(normal_tax_after_relief * surcharge_rate)
        special_cap_rate = min(surcharge_rate, surcharge_rule.special_rate_cap)
        surcharge_special = round_money(special_tax * special_cap_rate)
        surcharge_before_relief = round_money(surcharge_normal + surcharge_special)
    else:
        surcharge_before_relief = ZERO

    surcharge_marginal_relief = ZERO
    surcharge_after_relief = surcharge_before_relief

    if surcharge_rule.marginal_relief and surcharge_threshold_applied is not None:
        t_normal, t_stcg, t_ltcg = _trim_income_to_threshold(
            normal_income=normal_income,
            stcg_196=stcg_gross,
            ltcg_198_gross=ltcg_gross,
            threshold=surcharge_threshold_applied,
        )
        t_slab, t_special, _, t_surcharge = _raw_tax_and_surcharge(
            normal_income=t_normal,
            stcg_196=t_stcg,
            ltcg_198_gross=t_ltcg,
            slabs=slabs,
            surcharge_rule=surcharge_rule,
            rules=rules,
        )
        total_at_current = tax_after_rebate_and_relief + surcharge_before_relief
        max_allowed = t_slab + t_special + t_surcharge + (total_income - surcharge_threshold_applied)
        if total_at_current > max_allowed:
            surcharge_marginal_relief = round_money(total_at_current - max_allowed)
            surcharge_after_relief = round_money(max(ZERO, surcharge_before_relief - surcharge_marginal_relief))

    tax_before_cess = round_money(tax_after_rebate_and_relief + surcharge_after_relief)
    cess = round_money(tax_before_cess * rules.income_tax.cess.rate)
    final_tax = round_money(tax_before_cess + cess)

    return CoreTaxResult(
        slab_breakdown=slab_breakdown,
        slab_tax_before_rebate=slab_tax,
        taxable_stcg_196=taxable_stcg,
        taxable_ltcg_198=taxable_ltcg,
        special_rate_tax=special_tax,
        rebate_applied=rebate_applied,
        rebate_marginal_relief=rebate_marginal_relief,
        tax_after_rebate_and_relief=tax_after_rebate_and_relief,
        surcharge_threshold_applied=surcharge_threshold_applied,
        surcharge_rate=surcharge_rate,
        surcharge_before_relief=surcharge_before_relief,
        surcharge_marginal_relief=surcharge_marginal_relief,
        surcharge_after_relief=surcharge_after_relief,
        tax_before_cess=tax_before_cess,
        health_and_education_cess=cess,
        final_tax=final_tax,
    )


def build_regime_summary(
    *,
    regime: TaxRegime,
    gross_total_income: Decimal,
    hra_exemption: Decimal = ZERO,
    standard_deduction: Decimal = ZERO,
    family_pension_deduction: Decimal = ZERO,
    employer_nps_deduction: Decimal = ZERO,
    home_loan_interest_deduction: Decimal = ZERO,
    sec_123_80c_deduction: Decimal = ZERO,
    sec_124_nps_self_deduction: Decimal = ZERO,
    sec_126_health_insurance_deduction: Decimal = ZERO,
    sec_153_deposit_interest_deduction: Decimal = ZERO,
    normal_taxable_income: Decimal,
    stcg_sec_196: Decimal = ZERO,
    ltcg_sec_198: Decimal = ZERO,
    age: int,
    residency: ResidencyStatus,
    rules: TaxRules,
) -> RegimeTaxSummary:
    """Compute and package a full RegimeTaxSummary for either regime."""
    total_deductions = round_money(
        hra_exemption
        + standard_deduction
        + family_pension_deduction
        + employer_nps_deduction
        + home_loan_interest_deduction
        + sec_123_80c_deduction
        + sec_124_nps_self_deduction
        + sec_126_health_insurance_deduction
        + sec_153_deposit_interest_deduction
    )
    core = compute_core_income_tax(
        normal_taxable_income=normal_taxable_income,
        stcg_sec_196=stcg_sec_196,
        ltcg_sec_198=ltcg_sec_198,
        regime=regime,
        age=age,
        residency=residency,
        rules=rules,
    )
    total_taxable_income = round_money(
        max(ZERO, normal_taxable_income) + stcg_sec_196 + ltcg_sec_198
    )
    return RegimeTaxSummary(
        regime=regime,
        gross_total_income=round_money(gross_total_income),
        hra_exemption=round_money(hra_exemption),
        standard_deduction=round_money(standard_deduction),
        family_pension_deduction=round_money(family_pension_deduction),
        employer_nps_deduction=round_money(employer_nps_deduction),
        home_loan_interest_deduction=round_money(home_loan_interest_deduction),
        sec_123_80c_deduction=round_money(sec_123_80c_deduction),
        sec_124_nps_self_deduction=round_money(sec_124_nps_self_deduction),
        sec_126_health_insurance_deduction=round_money(sec_126_health_insurance_deduction),
        sec_153_deposit_interest_deduction=round_money(sec_153_deposit_interest_deduction),
        total_deductions_and_exemptions=total_deductions,
        taxable_normal_income=round_money(max(ZERO, normal_taxable_income)),
        taxable_stcg_196=core.taxable_stcg_196,
        taxable_ltcg_198=core.taxable_ltcg_198,
        total_taxable_income=total_taxable_income,
        slab_breakdown=core.slab_breakdown,
        slab_tax=core.slab_tax_before_rebate,
        special_rate_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge=core.surcharge_after_relief,
        health_and_education_cess=core.health_and_education_cess,
        final_tax=core.final_tax,
    )
