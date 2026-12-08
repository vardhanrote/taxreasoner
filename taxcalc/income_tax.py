"""Income tax calculators for Task Families 1, 2, 3, and 5 (FY 2026-27)."""

from __future__ import annotations

from decimal import Decimal

from taxcalc.engine import (
    ZERO,
    StepRecorder,
    build_regime_summary,
    compute_core_income_tax,
    compute_hra_exemption,
    resolve_age_group,
    round_money,
)
from taxcalc.loader import TaxRules, load_rules
from taxcalc.models import (
    MultiStepWordProblemInput,
    MultiStepWordProblemOutput,
    NewRegimeIncomeTaxInput,
    NewRegimeIncomeTaxOutput,
    RebateMarginalReliefInput,
    RebateMarginalReliefOutput,
    RegimeComparisonInput,
    RegimeComparisonOutput,
)


def _compute_new_regime_deductions(
    *,
    salary_and_pension: Decimal,
    family_pension: Decimal,
    basic_plus_da: Decimal,
    employer_nps_contribution: Decimal,
    rules: TaxRules,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute New Regime deductions: (standard_deduction, family_pension_ded, employer_nps_ded)."""
    ded_rules = rules.income_tax.new_regime.deductions

    std_ded = round_money(
        min(salary_and_pension, ded_rules.standard_deduction_salary_pension.amount)
    )

    fp_rule = ded_rules.family_pension
    fp_ded = (
        round_money(min(family_pension * fp_rule.fraction_of_pension, fp_rule.max_amount))
        if family_pension > 0
        else ZERO
    )

    nps_cap = round_money(basic_plus_da * ded_rules.employer_nps.max_rate_of_salary)
    nps_ded = round_money(min(employer_nps_contribution, nps_cap))

    return std_ded, fp_ded, nps_ded


def _compute_old_regime_deductions(
    *,
    data: RegimeComparisonInput | MultiStepWordProblemInput,
    salary_and_pension: Decimal,
    rules: TaxRules,
) -> dict[str, Decimal | bool]:
    """Compute Old Regime exemptions and Chapter VIII deductions from YAML rules."""
    old_deds = rules.income_tax.old_regime.deductions
    is_resident_senior = data.residency == "resident_individual" and data.age >= 60

    hra_exempt, is_metro = compute_hra_exemption(
        hra_received=data.hra_received,
        actual_rent_paid=data.actual_rent_paid,
        basic_plus_da=data.basic_plus_da,
        city=data.city,
        is_metro_override=data.is_metro_city,
        rules=rules,
    )
    taxable_salary_after_hra = max(ZERO, salary_and_pension - hra_exempt)
    std_ded = round_money(
        min(taxable_salary_after_hra, old_deds.standard_deduction_salary_pension.amount)
    )

    fp_rule = old_deds.family_pension
    fp_ded = (
        round_money(min(data.family_pension * fp_rule.fraction_of_pension, fp_rule.max_amount))
        if data.family_pension > 0
        else ZERO
    )

    nps_rate = (
        old_deds.sec_124_nps_employer.max_rate_government
        if data.employer_type in ("central_government", "state_government")
        else old_deds.sec_124_nps_employer.max_rate_private
    )
    emp_nps_ded = round_money(
        min(data.employer_nps_contribution, round_money(data.basic_plus_da * nps_rate))
    )

    home_loan_ded = round_money(
        min(
            data.home_loan_interest_self_occupied,
            old_deds.home_loan_interest_self_occupied.max_deduction,
        )
    )
    sec_123_ded = round_money(
        min(data.sec_123_80c_investments, old_deds.sec_123_investments.max_amount)
    )
    sec_124_self_ded = round_money(
        min(data.sec_124_80ccd1b_nps_self, old_deds.sec_124_nps_self.max_amount)
    )

    self_80d_cap = (
        old_deds.sec_126_health_insurance.self_family_senior
        if data.age >= 60
        else old_deds.sec_126_health_insurance.self_family_below_60
    )
    parents_80d_cap = (
        old_deds.sec_126_health_insurance.parents_senior
        if data.parents_senior_citizen
        else old_deds.sec_126_health_insurance.parents_below_60
    )
    sec_126_ded = round_money(
        min(data.sec_126_80d_self_family, self_80d_cap)
        + min(data.sec_126_80d_parents, parents_80d_cap)
    )

    sec_153_ded = ZERO
    if data.claim_sec_153_deposit_interest:
        if is_resident_senior:
            eligible_interest = data.savings_interest + data.fd_interest
            sec_153_ded = round_money(
                min(eligible_interest, old_deds.sec_153_deposit_interest.senior_citizen_deposits_max)
            )
        else:
            sec_153_ded = round_money(
                min(data.savings_interest, old_deds.sec_153_deposit_interest.non_senior_savings_max)
            )

    return {
        "is_metro": is_metro,
        "hra_exemption": hra_exempt,
        "standard_deduction": std_ded,
        "family_pension_deduction": fp_ded,
        "employer_nps_deduction": emp_nps_ded,
        "home_loan_interest_deduction": home_loan_ded,
        "sec_123_80c_deduction": sec_123_ded,
        "sec_124_nps_self_deduction": sec_124_self_ded,
        "sec_126_health_insurance_deduction": sec_126_ded,
        "sec_153_deposit_interest_deduction": sec_153_ded,
    }


def _record_core_steps(
    *,
    recorder: StepRecorder,
    label_prefix: str,
    normal_taxable_income: Decimal,
    slab_tax: Decimal,
    special_tax: Decimal,
    rebate_applied: Decimal,
    rebate_marginal_relief: Decimal,
    tax_after_rebate_and_relief: Decimal,
    surcharge_rate: Decimal,
    surcharge_before_relief: Decimal,
    surcharge_marginal_relief: Decimal,
    surcharge_after_relief: Decimal,
    cess: Decimal,
    final_tax: Decimal,
) -> None:
    recorder.add(
        f"{label_prefix}_slab_tax",
        "Compute progressive slab tax on normal taxable income.",
        str(slab_tax),
        inputs={"normal_taxable_income": str(normal_taxable_income)},
        citation="Section 202(1), Income-tax Act, 2025",
    )
    if special_tax > 0:
        recorder.add(
            f"{label_prefix}_special_rate_tax",
            "Compute special-rate capital gains tax (STCG u/s 196 @ 20%, LTCG u/s 198 @ 12.5% above Rs. 1.25L).",
            str(special_tax),
            citation="Sections 196 & 198, Income-tax Act, 2025",
        )
    if rebate_applied > 0 or rebate_marginal_relief > 0:
        recorder.add(
            f"{label_prefix}_rebate_and_relief",
            "Apply Section 156 tax rebate and/or marginal relief.",
            str(tax_after_rebate_and_relief),
            inputs={
                "rebate_applied": str(rebate_applied),
                "rebate_marginal_relief": str(rebate_marginal_relief),
            },
            citation="Section 156, Income-tax Act, 2025",
        )
    if surcharge_before_relief > 0 or surcharge_marginal_relief > 0:
        recorder.add(
            f"{label_prefix}_surcharge",
            "Apply applicable surcharge and surcharge marginal relief.",
            str(surcharge_after_relief),
            inputs={
                "surcharge_rate": str(surcharge_rate),
                "surcharge_before_relief": str(surcharge_before_relief),
                "surcharge_marginal_relief": str(surcharge_marginal_relief),
            },
            citation="Finance Act, 2026",
        )
    recorder.add(
        f"{label_prefix}_cess_and_total",
        "Add 4% Health and Education Cess on (income tax + surcharge).",
        str(final_tax),
        formula="tax_before_cess + 0.04 * tax_before_cess",
        inputs={
            "tax_after_rebate_and_relief": str(tax_after_rebate_and_relief),
            "surcharge": str(surcharge_after_relief),
            "health_and_education_cess": str(cess),
        },
        citation="Finance Act, 2026",
    )


# ---------------------------------------------------------------------------
# Family 1: Income tax, new regime
# ---------------------------------------------------------------------------


def calculate_new_regime_tax(
    data: NewRegimeIncomeTaxInput,
    rules: TaxRules | None = None,
) -> NewRegimeIncomeTaxOutput:
    """Task Family 1: Compute FY 2026-27 New Tax Regime income tax with steps."""
    rules = rules or load_rules("2026-27")
    recorder = StepRecorder()

    gross_total_income = round_money(
        data.gross_salary
        + data.pension
        + data.family_pension
        + data.fd_interest
        + data.savings_interest
        + data.other_income
    )
    recorder.add(
        "gross_total_income",
        "Sum all income sources (salary, pension, family pension, FD/savings interest, other income).",
        str(gross_total_income),
        inputs={
            "gross_salary": str(data.gross_salary),
            "pension": str(data.pension),
            "family_pension": str(data.family_pension),
            "fd_interest": str(data.fd_interest),
            "savings_interest": str(data.savings_interest),
            "other_income": str(data.other_income),
        },
    )

    salary_and_pension = data.gross_salary + data.pension
    std_ded, fp_ded, nps_ded = _compute_new_regime_deductions(
        salary_and_pension=salary_and_pension,
        family_pension=data.family_pension,
        basic_plus_da=data.basic_plus_da,
        employer_nps_contribution=data.employer_nps_contribution,
        rules=rules,
    )
    total_deductions = round_money(std_ded + fp_ded + nps_ded)
    recorder.add(
        "new_regime_deductions",
        "Apply allowed New Regime deductions: Standard Deduction (Sec 19), Family Pension (Sec 93(1)(d)), and Employer NPS up to 14% of Basic+DA (Sec 124(2)).",
        str(total_deductions),
        inputs={
            "standard_deduction": str(std_ded),
            "family_pension_deduction": str(fp_ded),
            "employer_nps_deduction": str(nps_ded),
        },
        citation="Sections 19, 93(1)(d), 124(2), Income-tax Act, 2025",
    )

    taxable_income = round_money(max(ZERO, gross_total_income - total_deductions))
    recorder.add(
        "taxable_income",
        "Subtract New Regime deductions from gross total income (floored at zero).",
        str(taxable_income),
        formula="max(0, gross_total_income - total_deductions)",
    )

    core = compute_core_income_tax(
        normal_taxable_income=taxable_income,
        regime="new",
        age=35,
        residency=data.residency,
        rules=rules,
    )
    _record_core_steps(
        recorder=recorder,
        label_prefix="new_regime",
        normal_taxable_income=taxable_income,
        slab_tax=core.slab_tax_before_rebate,
        special_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge_after_relief=core.surcharge_after_relief,
        cess=core.health_and_education_cess,
        final_tax=core.final_tax,
    )

    effective_rate = (
        round_money((core.final_tax / gross_total_income) * Decimal("100"))
        if gross_total_income > 0
        else ZERO
    )

    return NewRegimeIncomeTaxOutput(
        financial_year=rules.metadata.financial_year,
        steps=recorder.steps,
        gross_total_income=gross_total_income,
        standard_deduction=std_ded,
        family_pension_deduction=fp_ded,
        employer_nps_deduction=nps_ded,
        total_deductions=total_deductions,
        taxable_income=taxable_income,
        slab_breakdown=core.slab_breakdown,
        slab_tax=core.slab_tax_before_rebate,
        rebate_sec_156=core.rebate_applied,
        marginal_relief_rebate=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge=core.surcharge_after_relief,
        health_and_education_cess=core.health_and_education_cess,
        final_tax=core.final_tax,
        effective_tax_rate=effective_rate,
    )


# ---------------------------------------------------------------------------
# Family 2: Old vs New regime choice
# ---------------------------------------------------------------------------


def compare_regimes(
    data: RegimeComparisonInput,
    rules: TaxRules | None = None,
) -> RegimeComparisonOutput:
    """Task Family 2: Evaluate both New and Old regimes and recommend the cheaper one."""
    rules = rules or load_rules("2026-27")
    recorder = StepRecorder()

    gross_total_income = round_money(
        data.gross_salary
        + data.pension
        + data.family_pension
        + data.fd_interest
        + data.savings_interest
        + data.other_income
    )
    salary_and_pension = data.gross_salary + data.pension
    recorder.add(
        "gross_total_income",
        "Compute shared gross total income across salary, pension, family pension, interest, and other income.",
        str(gross_total_income),
    )

    # New Regime
    new_std, new_fp, new_nps = _compute_new_regime_deductions(
        salary_and_pension=salary_and_pension,
        family_pension=data.family_pension,
        basic_plus_da=data.basic_plus_da,
        employer_nps_contribution=data.employer_nps_contribution,
        rules=rules,
    )
    new_total_ded = round_money(new_std + new_fp + new_nps)
    new_taxable = round_money(max(ZERO, gross_total_income - new_total_ded))
    new_summary = build_regime_summary(
        regime="new",
        gross_total_income=gross_total_income,
        standard_deduction=new_std,
        family_pension_deduction=new_fp,
        employer_nps_deduction=new_nps,
        normal_taxable_income=new_taxable,
        age=data.age,
        residency=data.residency,
        rules=rules,
    )
    recorder.add(
        "new_regime_summary",
        "Compute New Tax Regime taxable income and final tax.",
        str(new_summary.final_tax),
        inputs={
            "total_deductions": str(new_summary.total_deductions_and_exemptions),
            "taxable_income": str(new_summary.taxable_normal_income),
            "slab_tax": str(new_summary.slab_tax),
            "rebate_and_relief": str(new_summary.rebate_applied + new_summary.rebate_marginal_relief),
            "surcharge": str(new_summary.surcharge),
            "cess": str(new_summary.health_and_education_cess),
        },
        citation="Sections 19, 124(2), 156, 202(1), Income-tax Act, 2025",
    )

    # Old Regime
    old_deds = _compute_old_regime_deductions(
        data=data,
        salary_and_pension=salary_and_pension,
        rules=rules,
    )
    old_total_ded = round_money(
        old_deds["hra_exemption"]  # type: ignore[operator]
        + old_deds["standard_deduction"]
        + old_deds["family_pension_deduction"]
        + old_deds["employer_nps_deduction"]
        + old_deds["home_loan_interest_deduction"]
        + old_deds["sec_123_80c_deduction"]
        + old_deds["sec_124_nps_self_deduction"]
        + old_deds["sec_126_health_insurance_deduction"]
        + old_deds["sec_153_deposit_interest_deduction"]
    )
    old_taxable = round_money(max(ZERO, gross_total_income - old_total_ded))
    old_summary = build_regime_summary(
        regime="old",
        gross_total_income=gross_total_income,
        hra_exemption=old_deds["hra_exemption"],  # type: ignore[arg-type]
        standard_deduction=old_deds["standard_deduction"],  # type: ignore[arg-type]
        family_pension_deduction=old_deds["family_pension_deduction"],  # type: ignore[arg-type]
        employer_nps_deduction=old_deds["employer_nps_deduction"],  # type: ignore[arg-type]
        home_loan_interest_deduction=old_deds["home_loan_interest_deduction"],  # type: ignore[arg-type]
        sec_123_80c_deduction=old_deds["sec_123_80c_deduction"],  # type: ignore[arg-type]
        sec_124_nps_self_deduction=old_deds["sec_124_nps_self_deduction"],  # type: ignore[arg-type]
        sec_126_health_insurance_deduction=old_deds["sec_126_health_insurance_deduction"],  # type: ignore[arg-type]
        sec_153_deposit_interest_deduction=old_deds["sec_153_deposit_interest_deduction"],  # type: ignore[arg-type]
        normal_taxable_income=old_taxable,
        age=data.age,
        residency=data.residency,
        rules=rules,
    )
    age_group = resolve_age_group(data.age, data.residency)
    recorder.add(
        "old_regime_summary",
        f"Compute Old Tax Regime ({age_group}) deductions (incl. HRA metro={old_deds['is_metro']}) and final tax.",
        str(old_summary.final_tax),
        inputs={
            "hra_exemption": str(old_summary.hra_exemption),
            "standard_deduction": str(old_summary.standard_deduction),
            "home_loan_interest_deduction": str(old_summary.home_loan_interest_deduction),
            "sec_123_80c_deduction": str(old_summary.sec_123_80c_deduction),
            "sec_124_nps_self_deduction": str(old_summary.sec_124_nps_self_deduction),
            "sec_126_health_insurance_deduction": str(old_summary.sec_126_health_insurance_deduction),
            "sec_153_deposit_interest_deduction": str(old_summary.sec_153_deposit_interest_deduction),
            "taxable_income": str(old_summary.taxable_normal_income),
        },
        citation="Chapter VIII (Secs 123, 124, 126, 153) & Rule 279, Income-tax Act/Rules",
    )

    if new_summary.final_tax < old_summary.final_tax:
        recommended = "new"
    elif old_summary.final_tax < new_summary.final_tax:
        recommended = "old"
    else:
        recommended = "equal"

    savings = round_money(abs(new_summary.final_tax - old_summary.final_tax))
    cheaper_tax = min(new_summary.final_tax, old_summary.final_tax)
    recorder.add(
        "regime_choice",
        "Compare final tax liabilities under New and Old regimes and select the lower liability.",
        recommended,
        inputs={
            "new_regime_tax": str(new_summary.final_tax),
            "old_regime_tax": str(old_summary.final_tax),
            "tax_savings": str(savings),
        },
    )

    return RegimeComparisonOutput(
        financial_year=rules.metadata.financial_year,
        steps=recorder.steps,
        new_regime_result=new_summary,
        old_regime_result=old_summary,
        recommended_regime=recommended,
        tax_savings=savings,
        final_tax=cheaper_tax,
    )


# ---------------------------------------------------------------------------
# Family 3: Rebate and marginal relief edge cases
# ---------------------------------------------------------------------------


def calculate_rebate_and_marginal_relief(
    data: RebateMarginalReliefInput,
    rules: TaxRules | None = None,
) -> RebateMarginalReliefOutput:
    """Task Family 3: Evaluate Section 156 rebate & surcharge marginal relief."""
    rules = rules or load_rules("2026-27")
    recorder = StepRecorder()

    normal_income = round_money(data.taxable_income)
    stcg_gross = round_money(data.stcg_sec_196)
    ltcg_gross = round_money(data.ltcg_sec_198)
    total_income = round_money(normal_income + stcg_gross + ltcg_gross)

    recorder.add(
        "taxable_income_classification",
        "Separate normal slab-rate taxable income from special-rate capital gains (Sec 196 & 198).",
        str(total_income),
        inputs={
            "normal_taxable_income": str(normal_income),
            "stcg_sec_196": str(stcg_gross),
            "ltcg_sec_198": str(ltcg_gross),
            "regime": data.regime,
            "residency": data.residency,
        },
    )

    core = compute_core_income_tax(
        normal_taxable_income=normal_income,
        stcg_sec_196=stcg_gross,
        ltcg_sec_198=ltcg_gross,
        regime=data.regime,
        age=data.age,
        residency=data.residency,
        rules=rules,
    )
    _record_core_steps(
        recorder=recorder,
        label_prefix="relief_eval",
        normal_taxable_income=normal_income,
        slab_tax=core.slab_tax_before_rebate,
        special_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge_after_relief=core.surcharge_after_relief,
        cess=core.health_and_education_cess,
        final_tax=core.final_tax,
    )

    return RebateMarginalReliefOutput(
        financial_year=rules.metadata.financial_year,
        regime=data.regime,
        steps=recorder.steps,
        normal_taxable_income=normal_income,
        special_rate_taxable_income=round_money(core.taxable_stcg_196 + core.taxable_ltcg_198),
        total_taxable_income=total_income,
        slab_breakdown=core.slab_breakdown,
        slab_tax_before_rebate=core.slab_tax_before_rebate,
        special_rate_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_threshold_applied=core.surcharge_threshold_applied,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge_after_relief=core.surcharge_after_relief,
        tax_before_cess=core.tax_before_cess,
        health_and_education_cess=core.health_and_education_cess,
        final_tax=core.final_tax,
    )


# ---------------------------------------------------------------------------
# Family 5: Multi-step word problems (mixed income + advance tax / TDS)
# ---------------------------------------------------------------------------


def _compute_presumptive_or_regular_freelance(
    data: MultiStepWordProblemInput,
    rules: TaxRules,
) -> Decimal:
    """Compute taxable professional/freelance income (44ADA or actual books)."""
    receipts = data.freelance_gross_receipts
    if receipts == 0:
        return ZERO

    if not data.freelance_presumptive_44ada:
        return round_money(max(ZERO, receipts - data.freelance_actual_expenses))

    rule_44ada = rules.income_tax.transaction_and_other_rates.presumptive_taxation.section_44ada_professionals
    cash_ratio = data.freelance_cash_receipts / receipts
    limit = (
        rule_44ada.gross_receipts_limit_low_cash
        if cash_ratio <= rule_44ada.max_cash_receipts_ratio
        else rule_44ada.gross_receipts_limit_standard
    )
    if receipts > limit:
        raise ValueError(
            f"Freelance gross receipts ({receipts}) exceed Section 44ADA eligibility limit ({limit})."
        )
    return round_money(receipts * rule_44ada.presumptive_profit_rate)


def _compute_presumptive_or_regular_business(
    data: MultiStepWordProblemInput,
    rules: TaxRules,
) -> Decimal:
    """Compute taxable business income (44AD or actual books)."""
    split_sum = data.business_digital_turnover + data.business_cash_turnover
    total_turnover = split_sum if split_sum > 0 else data.business_turnover
    if total_turnover == 0:
        return ZERO

    if not data.business_presumptive_44ad:
        return round_money(max(ZERO, total_turnover - data.business_actual_expenses))

    rule_44ad = rules.income_tax.transaction_and_other_rates.presumptive_taxation.section_44ad_business
    digital_part = data.business_digital_turnover
    cash_part = data.business_cash_turnover if split_sum > 0 else data.business_turnover
    cash_ratio = cash_part / total_turnover
    limit = (
        rule_44ad.turnover_limit_low_cash
        if cash_ratio <= rule_44ad.max_cash_turnover_ratio
        else rule_44ad.turnover_limit_standard
    )
    if total_turnover > limit:
        raise ValueError(
            f"Business turnover ({total_turnover}) exceeds Section 44AD eligibility limit ({limit})."
        )
    return round_money(
        digital_part * rule_44ad.digital_profit_rate + cash_part * rule_44ad.cash_profit_rate
    )


def calculate_word_problem(
    data: MultiStepWordProblemInput,
    rules: TaxRules | None = None,
) -> MultiStepWordProblemOutput:
    """Task Family 5: Mixed-income computation with presumptive rules and prepaid tax offset."""
    rules = rules or load_rules("2026-27")
    recorder = StepRecorder()

    salary_and_pension = round_money(data.gross_salary + data.pension)
    freelance_taxable = _compute_presumptive_or_regular_freelance(data, rules)
    business_taxable = _compute_presumptive_or_regular_business(data, rules)
    other_sources_gross = round_money(
        data.family_pension + data.fd_interest + data.savings_interest + data.other_income
    )

    income_heads = {
        "salary_and_pension_gross": salary_and_pension,
        "freelance_taxable": freelance_taxable,
        "business_taxable": business_taxable,
        "other_sources_gross": other_sources_gross,
        "stcg_sec_196_gross": round_money(data.stcg_sec_196),
        "ltcg_sec_198_gross": round_money(data.ltcg_sec_198),
    }
    gross_normal_income = round_money(
        salary_and_pension + freelance_taxable + business_taxable + other_sources_gross
    )
    gross_total_income = round_money(
        gross_normal_income + data.stcg_sec_196 + data.ltcg_sec_198
    )
    recorder.add(
        "aggregate_income_heads",
        "Compute taxable business/freelance profit (44ADA/44AD or actuals) and aggregate all heads.",
        str(gross_total_income),
        inputs={k: str(v) for k, v in income_heads.items()},
        citation="Sections 44ADA/44AD, Income-tax Act, 2025",
    )

    if data.regime == "new":
        std_ded, fp_ded, nps_ded = _compute_new_regime_deductions(
            salary_and_pension=salary_and_pension,
            family_pension=data.family_pension,
            basic_plus_da=data.basic_plus_da,
            employer_nps_contribution=data.employer_nps_contribution,
            rules=rules,
        )
        total_deductions = round_money(std_ded + fp_ded + nps_ded)
        ded_inputs = {
            "standard_deduction": str(std_ded),
            "family_pension_deduction": str(fp_ded),
            "employer_nps_deduction": str(nps_ded),
        }
    else:
        old_deds = _compute_old_regime_deductions(
            data=data,
            salary_and_pension=salary_and_pension,
            rules=rules,
        )
        total_deductions = round_money(
            old_deds["hra_exemption"]  # type: ignore[operator]
            + old_deds["standard_deduction"]
            + old_deds["family_pension_deduction"]
            + old_deds["employer_nps_deduction"]
            + old_deds["home_loan_interest_deduction"]
            + old_deds["sec_123_80c_deduction"]
            + old_deds["sec_124_nps_self_deduction"]
            + old_deds["sec_126_health_insurance_deduction"]
            + old_deds["sec_153_deposit_interest_deduction"]
        )
        ded_inputs = {k: str(v) for k, v in old_deds.items() if k != "is_metro"}

    taxable_normal_income = round_money(max(ZERO, gross_normal_income - total_deductions))
    recorder.add(
        "deductions_and_normal_taxable_income",
        f"Apply {data.regime} regime deductions against normal income (special-rate capital gains are isolated).",
        str(taxable_normal_income),
        inputs={"total_deductions": str(total_deductions), **ded_inputs},
    )

    core = compute_core_income_tax(
        normal_taxable_income=taxable_normal_income,
        stcg_sec_196=data.stcg_sec_196,
        ltcg_sec_198=data.ltcg_sec_198,
        regime=data.regime,
        age=data.age,
        residency=data.residency,
        rules=rules,
    )
    _record_core_steps(
        recorder=recorder,
        label_prefix="word_problem",
        normal_taxable_income=taxable_normal_income,
        slab_tax=core.slab_tax_before_rebate,
        special_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        tax_after_rebate_and_relief=core.tax_after_rebate_and_relief,
        surcharge_rate=core.surcharge_rate,
        surcharge_before_relief=core.surcharge_before_relief,
        surcharge_marginal_relief=core.surcharge_marginal_relief,
        surcharge_after_relief=core.surcharge_after_relief,
        cess=core.health_and_education_cess,
        final_tax=core.final_tax,
    )

    total_prepaid = round_money(data.tds_deducted + data.advance_tax_paid + data.tcs_collected)
    net_position = round_money(core.final_tax - total_prepaid)
    balance_due = round_money(max(ZERO, net_position))
    refund_due = round_money(max(ZERO, -net_position))

    recorder.add(
        "prepaid_tax_offset",
        "Subtract TDS, TCS, and advance tax paid from total tax liability to compute balance due or refund.",
        str(balance_due),
        formula="max(0, total_tax_liability - (tds_deducted + advance_tax_paid + tcs_collected))",
        inputs={
            "total_tax_liability": str(core.final_tax),
            "tds_deducted": str(data.tds_deducted),
            "advance_tax_paid": str(data.advance_tax_paid),
            "tcs_collected": str(data.tcs_collected),
            "total_prepaid_taxes": str(total_prepaid),
            "refund_due": str(refund_due),
        },
    )

    total_taxable_income = round_money(
        taxable_normal_income + core.taxable_stcg_196 + core.taxable_ltcg_198
    )

    return MultiStepWordProblemOutput(
        financial_year=rules.metadata.financial_year,
        regime=data.regime,
        steps=recorder.steps,
        income_heads=income_heads,
        gross_total_income=gross_total_income,
        total_deductions_and_exemptions=total_deductions,
        taxable_normal_income=taxable_normal_income,
        taxable_stcg_196=core.taxable_stcg_196,
        taxable_ltcg_198=core.taxable_ltcg_198,
        total_taxable_income=total_taxable_income,
        slab_breakdown=core.slab_breakdown,
        slab_tax=core.slab_tax_before_rebate,
        special_rate_tax=core.special_rate_tax,
        rebate_applied=core.rebate_applied,
        rebate_marginal_relief=core.rebate_marginal_relief,
        surcharge=core.surcharge_after_relief,
        health_and_education_cess=core.health_and_education_cess,
        total_tax_liability=core.final_tax,
        total_prepaid_taxes=total_prepaid,
        balance_tax_due=balance_due,
        refund_due=refund_due,
        net_tax_position=net_position,
        final_tax=balance_due,
    )
