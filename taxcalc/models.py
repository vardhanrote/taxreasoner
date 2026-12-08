"""Pydantic input/output schemas for all 5 TaxReasoner task families."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNegativeDecimal = Annotated[Decimal, Field(ge=Decimal("0"))]

TaskFamily = Literal[
    "new_regime_income_tax",
    "regime_comparison",
    "rebate_marginal_relief",
    "gst_invoice",
    "multi_step_word_problem",
]

ResidencyStatus = Literal["resident_individual", "non_resident"]
EmployerType = Literal["private_sector", "central_government", "state_government"]
TaxRegime = Literal["new", "old"]
GstSlabId = Literal[
    "nil",
    "special_diamonds",
    "special_precious_metals",
    "merit",
    "standard",
    "demerit",
]


class CalculationStep(BaseModel):
    """Single auditable intermediate reasoning/arithmetic step."""

    model_config = ConfigDict(frozen=True)

    step_number: int
    name: str
    description: str
    formula: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    result: Any
    citation: str | None = None


class SlabTaxBreakdown(BaseModel):
    """Tax computed within a single income slab."""

    model_config = ConfigDict(frozen=True)

    min_income: Decimal
    max_income: Decimal | None
    rate: Decimal
    taxable_amount_in_slab: Decimal
    tax_in_slab: Decimal


class RegimeTaxSummary(BaseModel):
    """Detailed breakdown for a single income tax regime calculation."""

    model_config = ConfigDict(frozen=True)

    regime: TaxRegime
    gross_total_income: Decimal
    hra_exemption: Decimal = Decimal("0")
    standard_deduction: Decimal = Decimal("0")
    family_pension_deduction: Decimal = Decimal("0")
    employer_nps_deduction: Decimal = Decimal("0")
    home_loan_interest_deduction: Decimal = Decimal("0")
    sec_123_80c_deduction: Decimal = Decimal("0")
    sec_124_nps_self_deduction: Decimal = Decimal("0")
    sec_126_health_insurance_deduction: Decimal = Decimal("0")
    sec_153_deposit_interest_deduction: Decimal = Decimal("0")
    total_deductions_and_exemptions: Decimal
    taxable_normal_income: Decimal
    taxable_stcg_196: Decimal = Decimal("0")
    taxable_ltcg_198: Decimal = Decimal("0")
    total_taxable_income: Decimal
    slab_breakdown: list[SlabTaxBreakdown]
    slab_tax: Decimal
    special_rate_tax: Decimal = Decimal("0")
    rebate_applied: Decimal = Decimal("0")
    rebate_marginal_relief: Decimal = Decimal("0")
    tax_after_rebate_and_relief: Decimal
    surcharge_rate: Decimal = Decimal("0")
    surcharge_before_relief: Decimal = Decimal("0")
    surcharge_marginal_relief: Decimal = Decimal("0")
    surcharge: Decimal = Decimal("0")
    health_and_education_cess: Decimal
    final_tax: Decimal


# ---------------------------------------------------------------------------
# Family 1: Income tax, new regime
# ---------------------------------------------------------------------------


class NewRegimeIncomeTaxInput(BaseModel):
    """Input schema for Family 1: New Tax Regime income tax calculation."""

    gross_salary: NonNegativeDecimal = Decimal("0")
    pension: NonNegativeDecimal = Decimal("0")
    family_pension: NonNegativeDecimal = Decimal("0")
    fd_interest: NonNegativeDecimal = Decimal("0")
    savings_interest: NonNegativeDecimal = Decimal("0")
    other_income: NonNegativeDecimal = Decimal("0")
    basic_plus_da: NonNegativeDecimal = Decimal("0")
    employer_nps_contribution: NonNegativeDecimal = Decimal("0")
    residency: ResidencyStatus = "resident_individual"

    @model_validator(mode="after")
    def _validate_nps_salary_base(self) -> NewRegimeIncomeTaxInput:
        if self.employer_nps_contribution > 0 and self.basic_plus_da == 0:
            raise ValueError(
                "basic_plus_da must be > 0 when employer_nps_contribution > 0 "
                "to apply the 14% Section 124(2) cap."
            )
        return self


class NewRegimeIncomeTaxOutput(BaseModel):
    """Output schema for Family 1: New Tax Regime calculation with steps."""

    task_family: Literal["new_regime_income_tax"] = "new_regime_income_tax"
    financial_year: str = "2026-27"
    steps: list[CalculationStep]
    gross_total_income: Decimal
    standard_deduction: Decimal
    family_pension_deduction: Decimal
    employer_nps_deduction: Decimal
    total_deductions: Decimal
    taxable_income: Decimal
    slab_breakdown: list[SlabTaxBreakdown]
    slab_tax: Decimal
    rebate_sec_156: Decimal
    marginal_relief_rebate: Decimal
    tax_after_rebate_and_relief: Decimal
    surcharge_rate: Decimal
    surcharge_before_relief: Decimal
    surcharge_marginal_relief: Decimal
    surcharge: Decimal
    health_and_education_cess: Decimal
    final_tax: Decimal
    effective_tax_rate: Decimal


# ---------------------------------------------------------------------------
# Family 2: Old vs New regime choice
# ---------------------------------------------------------------------------


class RegimeComparisonInput(BaseModel):
    """Input schema for Family 2: Old vs New tax regime comparison."""

    gross_salary: NonNegativeDecimal = Decimal("0")
    basic_plus_da: NonNegativeDecimal = Decimal("0")
    pension: NonNegativeDecimal = Decimal("0")
    family_pension: NonNegativeDecimal = Decimal("0")
    fd_interest: NonNegativeDecimal = Decimal("0")
    savings_interest: NonNegativeDecimal = Decimal("0")
    other_income: NonNegativeDecimal = Decimal("0")
    employer_nps_contribution: NonNegativeDecimal = Decimal("0")
    employer_type: EmployerType = "private_sector"
    age: int = Field(default=35, ge=18, le=120)
    residency: ResidencyStatus = "resident_individual"

    # Old-regime exemptions & Chapter VIII deductions
    hra_received: NonNegativeDecimal = Decimal("0")
    actual_rent_paid: NonNegativeDecimal = Decimal("0")
    city: str = "non_metro"
    is_metro_city: bool | None = None
    home_loan_interest_self_occupied: NonNegativeDecimal = Decimal("0")
    sec_123_80c_investments: NonNegativeDecimal = Decimal("0")
    sec_124_80ccd1b_nps_self: NonNegativeDecimal = Decimal("0")
    sec_126_80d_self_family: NonNegativeDecimal = Decimal("0")
    sec_126_80d_parents: NonNegativeDecimal = Decimal("0")
    parents_senior_citizen: bool = False
    claim_sec_153_deposit_interest: bool = True

    @model_validator(mode="after")
    def _validate_salary_bases(self) -> RegimeComparisonInput:
        if self.employer_nps_contribution > 0 and self.basic_plus_da == 0:
            raise ValueError(
                "basic_plus_da must be > 0 when employer_nps_contribution > 0."
            )
        if self.hra_received > 0 and self.actual_rent_paid > 0 and self.basic_plus_da == 0:
            raise ValueError(
                "basic_plus_da must be > 0 to compute HRA exemption under Rule 279."
            )
        return self


class RegimeComparisonOutput(BaseModel):
    """Output schema for Family 2: Old vs New regime choice with both totals."""

    task_family: Literal["regime_comparison"] = "regime_comparison"
    financial_year: str = "2026-27"
    steps: list[CalculationStep]
    new_regime_result: RegimeTaxSummary
    old_regime_result: RegimeTaxSummary
    recommended_regime: Literal["new", "old", "equal"]
    tax_savings: Decimal
    final_tax: Decimal


# ---------------------------------------------------------------------------
# Family 3: Rebate and marginal relief edge cases
# ---------------------------------------------------------------------------


class RebateMarginalReliefInput(BaseModel):
    """Input schema for Family 3: Section 156 rebate & surcharge marginal relief."""

    taxable_income: NonNegativeDecimal
    stcg_sec_196: NonNegativeDecimal = Decimal("0")
    ltcg_sec_198: NonNegativeDecimal = Decimal("0")
    regime: TaxRegime = "new"
    age: int = Field(default=35, ge=18, le=120)
    residency: ResidencyStatus = "resident_individual"


class RebateMarginalReliefOutput(BaseModel):
    """Output schema for Family 3: Rebate and marginal relief breakdown."""

    task_family: Literal["rebate_marginal_relief"] = "rebate_marginal_relief"
    financial_year: str = "2026-27"
    regime: TaxRegime
    steps: list[CalculationStep]
    normal_taxable_income: Decimal
    special_rate_taxable_income: Decimal
    total_taxable_income: Decimal
    slab_breakdown: list[SlabTaxBreakdown]
    slab_tax_before_rebate: Decimal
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


# ---------------------------------------------------------------------------
# Family 4: GST invoice
# ---------------------------------------------------------------------------


class GstLineItemInput(BaseModel):
    """Single line item on a GST invoice."""

    description: str = Field(min_length=1)
    quantity: Decimal = Field(default=Decimal("1"), gt=Decimal("0"))
    unit_price: NonNegativeDecimal
    discount: NonNegativeDecimal = Decimal("0")
    gst_rate: Decimal | None = None
    slab_id: GstSlabId | None = None
    is_exempt: bool = False
    hsn_sac: str | None = None

    @model_validator(mode="after")
    def _validate_rate_source(self) -> GstLineItemInput:
        gross = self.quantity * self.unit_price
        if self.discount > gross:
            raise ValueError(
                f"Discount ({self.discount}) cannot exceed gross item value ({gross})."
            )
        if not self.is_exempt and self.gst_rate is None and self.slab_id is None:
            raise ValueError(
                "Non-exempt GST line item must specify either gst_rate or slab_id."
            )
        return self


class GstLineItemOutput(BaseModel):
    """Computed GST breakdown for a single line item."""

    model_config = ConfigDict(frozen=True)

    description: str
    hsn_sac: str | None = None
    quantity: Decimal
    unit_price: Decimal
    discount: Decimal
    taxable_value: Decimal
    slab_id: str
    gst_rate: Decimal
    cgst: Decimal
    sgst: Decimal
    igst: Decimal
    total_tax: Decimal
    line_total: Decimal


class GstInvoiceInput(BaseModel):
    """Input schema for Family 4: Multi-line-item GST invoice."""

    supplier_state: str = Field(min_length=1)
    buyer_state: str = Field(min_length=1)
    line_items: list[GstLineItemInput] = Field(min_length=1)


class GstInvoiceOutput(BaseModel):
    """Output schema for Family 4: CGST/SGST vs IGST split & invoice total."""

    task_family: Literal["gst_invoice"] = "gst_invoice"
    financial_year: str = "2026-27"
    steps: list[CalculationStep]
    supplier_state: str
    buyer_state: str
    supply_type: Literal["intra_state", "inter_state"]
    line_items: list[GstLineItemOutput]
    total_taxable_value: Decimal
    total_cgst: Decimal
    total_sgst: Decimal
    total_igst: Decimal
    total_gst: Decimal
    final_tax: Decimal
    invoice_total: Decimal


# ---------------------------------------------------------------------------
# Family 5: Multi-step word problems
# ---------------------------------------------------------------------------


class MultiStepWordProblemInput(BaseModel):
    """Input schema for Family 5: Mixed-income & advance-tax word problems."""

    regime: TaxRegime = "new"
    age: int = Field(default=35, ge=18, le=120)
    residency: ResidencyStatus = "resident_individual"

    # Salary & pension
    gross_salary: NonNegativeDecimal = Decimal("0")
    basic_plus_da: NonNegativeDecimal = Decimal("0")
    pension: NonNegativeDecimal = Decimal("0")
    family_pension: NonNegativeDecimal = Decimal("0")
    employer_nps_contribution: NonNegativeDecimal = Decimal("0")
    employer_type: EmployerType = "private_sector"

    # Freelance / Professional income (Section 44ADA)
    freelance_gross_receipts: NonNegativeDecimal = Decimal("0")
    freelance_cash_receipts: NonNegativeDecimal = Decimal("0")
    freelance_presumptive_44ada: bool = True
    freelance_actual_expenses: NonNegativeDecimal = Decimal("0")

    # Business income (Section 44AD)
    business_turnover: NonNegativeDecimal = Decimal("0")
    business_digital_turnover: NonNegativeDecimal = Decimal("0")
    business_cash_turnover: NonNegativeDecimal = Decimal("0")
    business_presumptive_44ad: bool = True
    business_actual_expenses: NonNegativeDecimal = Decimal("0")

    # Other income & Capital Gains
    fd_interest: NonNegativeDecimal = Decimal("0")
    savings_interest: NonNegativeDecimal = Decimal("0")
    other_income: NonNegativeDecimal = Decimal("0")
    stcg_sec_196: NonNegativeDecimal = Decimal("0")
    ltcg_sec_198: NonNegativeDecimal = Decimal("0")

    # Old-regime deductions (ignored if regime == "new")
    hra_received: NonNegativeDecimal = Decimal("0")
    actual_rent_paid: NonNegativeDecimal = Decimal("0")
    city: str = "non_metro"
    is_metro_city: bool | None = None
    home_loan_interest_self_occupied: NonNegativeDecimal = Decimal("0")
    sec_123_80c_investments: NonNegativeDecimal = Decimal("0")
    sec_124_80ccd1b_nps_self: NonNegativeDecimal = Decimal("0")
    sec_126_80d_self_family: NonNegativeDecimal = Decimal("0")
    sec_126_80d_parents: NonNegativeDecimal = Decimal("0")
    parents_senior_citizen: bool = False
    claim_sec_153_deposit_interest: bool = True

    # Prepaid taxes
    tds_deducted: NonNegativeDecimal = Decimal("0")
    advance_tax_paid: NonNegativeDecimal = Decimal("0")
    tcs_collected: NonNegativeDecimal = Decimal("0")

    @model_validator(mode="after")
    def _validate_mixed_inputs(self) -> MultiStepWordProblemInput:
        if self.employer_nps_contribution > 0 and self.basic_plus_da == 0:
            raise ValueError(
                "basic_plus_da must be > 0 when employer_nps_contribution > 0."
            )
        if self.hra_received > 0 and self.actual_rent_paid > 0 and self.basic_plus_da == 0:
            raise ValueError(
                "basic_plus_da must be > 0 to compute HRA exemption."
            )
        if self.freelance_cash_receipts > self.freelance_gross_receipts:
            raise ValueError(
                "freelance_cash_receipts cannot exceed freelance_gross_receipts."
            )
        if self.business_digital_turnover + self.business_cash_turnover > 0 and self.business_turnover > 0:
            if self.business_digital_turnover + self.business_cash_turnover != self.business_turnover:
                raise ValueError(
                    "When specifying business_digital_turnover and business_cash_turnover alongside "
                    "business_turnover, their sum must equal business_turnover."
                )
        return self


class MultiStepWordProblemOutput(BaseModel):
    """Output schema for Family 5: Mixed income, tax liability, and balance due."""

    task_family: Literal["multi_step_word_problem"] = "multi_step_word_problem"
    financial_year: str = "2026-27"
    regime: TaxRegime
    steps: list[CalculationStep]
    income_heads: dict[str, Decimal]
    gross_total_income: Decimal
    total_deductions_and_exemptions: Decimal
    taxable_normal_income: Decimal
    taxable_stcg_196: Decimal
    taxable_ltcg_198: Decimal
    total_taxable_income: Decimal
    slab_breakdown: list[SlabTaxBreakdown]
    slab_tax: Decimal
    special_rate_tax: Decimal
    rebate_applied: Decimal
    rebate_marginal_relief: Decimal
    surcharge: Decimal
    health_and_education_cess: Decimal
    total_tax_liability: Decimal
    total_prepaid_taxes: Decimal
    balance_tax_due: Decimal
    refund_due: Decimal
    net_tax_position: Decimal
    final_tax: Decimal
