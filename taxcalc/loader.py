"""YAML rule loader and typed configuration models for TaxReasoner."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class SourceCitation(BaseModel):
    """Official citation entry from the tax rules metadata."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    publisher: str
    url: str


class RulesMetadata(BaseModel):
    """Top-level metadata and official source registry for a rule file."""

    model_config = ConfigDict(frozen=True)

    financial_year: str
    tax_year: str
    assessment_year: str
    effective_from: str
    effective_to: str
    currency: str
    last_verified: str
    sources: list[SourceCitation]


class TaxSlabRule(BaseModel):
    """Single progressive tax or surcharge slab."""

    model_config = ConfigDict(frozen=True)

    min_income: Decimal
    max_income: Decimal | None = None
    rate: Decimal


class CessRule(BaseModel):
    """Health and Education Cess rule."""

    model_config = ConfigDict(frozen=True)

    name: str
    rate: Decimal
    applies_to: str
    citations: list[str] = Field(default_factory=list)


class StandardDeductionRule(BaseModel):
    """Standard deduction on salary/pension."""

    model_config = ConfigDict(frozen=True)

    amount: Decimal
    section: str | None = None
    citations: list[str] = Field(default_factory=list)


class FamilyPensionRule(BaseModel):
    """Deduction on family pension under Income from Other Sources."""

    model_config = ConfigDict(frozen=True)

    fraction_of_pension: Decimal
    max_amount: Decimal
    rule: str
    section: str | None = None
    citations: list[str] = Field(default_factory=list)


class NewRegimeEmployerNpsRule(BaseModel):
    """Employer NPS deduction under the New Tax Regime."""

    model_config = ConfigDict(frozen=True)

    max_rate_of_salary: Decimal
    salary_definition: str
    eligible_employers: list[str]
    section: str
    citations: list[str] = Field(default_factory=list)


class NewRegimeDeductionsRule(BaseModel):
    """Allowed deductions under the New Tax Regime."""

    model_config = ConfigDict(frozen=True)

    standard_deduction_salary_pension: StandardDeductionRule
    family_pension: FamilyPensionRule
    employer_nps: NewRegimeEmployerNpsRule
    disallowed_chapter_viii_deductions: list[str] = Field(default_factory=list)


class RebateRule(BaseModel):
    """Section 156 (erstwhile Section 87A) tax rebate rule."""

    model_config = ConfigDict(frozen=True)

    section: str
    eligible_residency: list[str]
    max_taxable_income: Decimal
    max_rebate_amount: Decimal
    effective_zero_tax_salary: Decimal | None = None
    excludes_special_rate_income: bool = True
    marginal_relief: bool = False
    marginal_relief_rule: str | None = None
    citations: list[str] = Field(default_factory=list)


class SurchargeRule(BaseModel):
    """Surcharge tiers, special-rate cap, and marginal relief flag."""

    model_config = ConfigDict(frozen=True)

    max_rate: Decimal
    special_rate_cap: Decimal
    special_rate_cap_applies_to: list[str] = Field(default_factory=list)
    marginal_relief: bool = True
    tiers: list[TaxSlabRule]
    citations: list[str] = Field(default_factory=list)


class NewRegimeRule(BaseModel):
    """Complete New Tax Regime configuration."""

    model_config = ConfigDict(frozen=True)

    section: str
    is_default: bool
    applicable_to: list[str]
    slabs: list[TaxSlabRule]
    deductions: NewRegimeDeductionsRule
    rebate: RebateRule
    surcharge: SurchargeRule
    citations: list[str] = Field(default_factory=list)


class AgeSlabGroup(BaseModel):
    """Age-specific Old Regime slab schedule."""

    model_config = ConfigDict(frozen=True)

    description: str
    slabs: list[TaxSlabRule]


class OldRegimeNpsEmployerRule(BaseModel):
    """Employer NPS deduction caps under the Old Tax Regime."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    section: str
    max_rate_government: Decimal
    max_rate_private: Decimal
    citations: list[str] = Field(default_factory=list)


class HealthInsuranceRule(BaseModel):
    """Section 126 (erstwhile 80D) caps."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    section: str
    self_family_below_60: Decimal
    self_family_senior: Decimal
    parents_below_60: Decimal
    parents_senior: Decimal
    citations: list[str] = Field(default_factory=list)


class DepositInterestRule(BaseModel):
    """Section 153 (erstwhile 80TTA/80TTB) caps."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    section: str
    non_senior_savings_max: Decimal
    senior_citizen_deposits_max: Decimal
    citations: list[str] = Field(default_factory=list)


class HraExemptionRule(BaseModel):
    """HRA exemption rule including Rule 279 metro cities."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    rule: str
    metro_rate: Decimal
    non_metro_rate: Decimal
    salary_excess_rent_rate: Decimal
    metro_cities: list[str]
    citations: list[str] = Field(default_factory=list)


class HomeLoanInterestRule(BaseModel):
    """Self-occupied house property interest deduction cap."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    max_deduction: Decimal
    citations: list[str] = Field(default_factory=list)


class CappedSectionRule(BaseModel):
    """Generic capped deduction rule (e.g., 80C / 80CCD(1B))."""

    model_config = ConfigDict(frozen=True)

    erstwhile_section: str
    section: str
    max_amount: Decimal
    citations: list[str] = Field(default_factory=list)


class OldRegimeDeductionsRule(BaseModel):
    """Allowed exemptions and deductions under the Old Tax Regime."""

    model_config = ConfigDict(frozen=True)

    standard_deduction_salary_pension: StandardDeductionRule
    family_pension: FamilyPensionRule
    sec_123_investments: CappedSectionRule
    sec_124_nps_self: CappedSectionRule
    sec_124_nps_employer: OldRegimeNpsEmployerRule
    sec_126_health_insurance: HealthInsuranceRule
    sec_153_deposit_interest: DepositInterestRule
    hra_exemption: HraExemptionRule
    home_loan_interest_self_occupied: HomeLoanInterestRule


class OldRegimeRule(BaseModel):
    """Complete Old Tax Regime configuration."""

    model_config = ConfigDict(frozen=True)

    is_default: bool
    opt_in_requirement: str
    slabs_by_age: dict[str, AgeSlabGroup]
    deductions: OldRegimeDeductionsRule
    rebate: RebateRule
    surcharge: SurchargeRule
    citations: list[str] = Field(default_factory=list)


class CapitalGainRateRule(BaseModel):
    """Special-rate capital gain rule."""

    model_config = ConfigDict(frozen=True)

    section: str
    rate: Decimal
    annual_exemption: Decimal = Decimal("0")
    holding_period_max_months: int | None = None
    holding_period_min_months_exclusive: int | None = None
    indexation_available: bool | None = None
    citations: list[str] = Field(default_factory=list)


class CapitalGainsRule(BaseModel):
    """Capital gains configuration."""

    model_config = ConfigDict(frozen=True)

    stcg_listed_equity_stt: CapitalGainRateRule
    ltcg_listed_equity_stt: CapitalGainRateRule
    ltcg_general: CapitalGainRateRule
    share_buyback: dict[str, Any]


class Presumptive44AdaRule(BaseModel):
    """Section 44ADA presumptive taxation for professionals."""

    model_config = ConfigDict(frozen=True)

    presumptive_profit_rate: Decimal
    gross_receipts_limit_standard: Decimal
    gross_receipts_limit_low_cash: Decimal
    max_cash_receipts_ratio: Decimal
    citations: list[str] = Field(default_factory=list)


class Presumptive44AdRule(BaseModel):
    """Section 44AD presumptive taxation for small businesses."""

    model_config = ConfigDict(frozen=True)

    digital_profit_rate: Decimal
    cash_profit_rate: Decimal
    turnover_limit_standard: Decimal
    turnover_limit_low_cash: Decimal
    max_cash_turnover_ratio: Decimal
    citations: list[str] = Field(default_factory=list)


class PresumptiveTaxationRule(BaseModel):
    """Presumptive taxation rules."""

    model_config = ConfigDict(frozen=True)

    section_44ada_professionals: Presumptive44AdaRule
    section_44ad_business: Presumptive44AdRule


class TransactionAndOtherRatesRule(BaseModel):
    """STT, TCS, MAT, and presumptive rules."""

    model_config = ConfigDict(frozen=True)

    securities_transaction_tax: dict[str, Any]
    tcs_rationalized: dict[str, Any]
    corporate_mat: dict[str, Any]
    presumptive_taxation: PresumptiveTaxationRule


class IncomeTaxRules(BaseModel):
    """All direct income tax rules for the financial year."""

    model_config = ConfigDict(frozen=True)

    governing_statutes: list[str]
    default_regime: str
    cess: CessRule
    new_regime: NewRegimeRule
    old_regime: OldRegimeRule
    capital_gains: CapitalGainsRule
    transaction_and_other_rates: TransactionAndOtherRatesRule


class GstSlabRule(BaseModel):
    """Single GST 2.0 rate slab."""

    model_config = ConfigDict(frozen=True)

    id: str
    total_rate: Decimal
    cgst_rate: Decimal
    sgst_rate: Decimal
    igst_rate: Decimal
    label: str
    examples: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


class GstRules(BaseModel):
    """All GST 2.0 rules for the financial year."""

    model_config = ConfigDict(frozen=True)

    framework: str
    reform_effective_date: str
    tobacco_40pct_effective_date: str
    phased_out_slabs: list[Decimal]
    intra_state_split: str
    inter_state_tax: str
    rate_slabs: list[GstSlabRule]
    composition_scheme: dict[str, Any]
    compliance_updates_57th_council: dict[str, Any]
    citations: list[str] = Field(default_factory=list)


class TaxRules(BaseModel):
    """Root validated rule container loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    metadata: RulesMetadata
    income_tax: IncomeTaxRules
    gst: GstRules

    def get_source_map(self) -> dict[str, SourceCitation]:
        """Return a mapping of citation ID to official source metadata."""
        return {src.id: src for src in self.metadata.sources}

    def get_gst_slab_by_id(self, slab_id: str) -> GstSlabRule | None:
        """Look up a GST slab by its canonical identifier."""
        for slab in self.gst.rate_slabs:
            if slab.id == slab_id:
                return slab
        return None

    def get_gst_slab_by_rate(self, rate: Decimal) -> GstSlabRule | None:
        """Look up a GST slab by its total fractional rate (e.g., Decimal('0.18'))."""
        for slab in self.gst.rate_slabs:
            if slab.total_rate == rate:
                return slab
        return None


RULES_DIR = Path(__file__).resolve().parent / "rules"


@lru_cache(maxsize=4)
def load_rules(financial_year: str = "2026-27") -> TaxRules:
    """Load and validate the official tax rules YAML for a financial year."""
    normalized = financial_year.replace("-", "_")
    rule_path = RULES_DIR / f"fy{normalized}.yaml"
    if not rule_path.exists():
        raise FileNotFoundError(f"Tax rules file not found for FY {financial_year}: {rule_path}")
    with rule_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)
    return TaxRules.model_validate(raw_data)
