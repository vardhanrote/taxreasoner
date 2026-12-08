"""TaxReasoner deterministic Indian Income Tax & GST calculator package."""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel

from taxcalc.gst import calculate_gst_invoice
from taxcalc.income_tax import (
    calculate_new_regime_tax,
    calculate_rebate_and_marginal_relief,
    calculate_word_problem,
    compare_regimes,
)
from taxcalc.loader import TaxRules, load_rules
from taxcalc.models import (
    CalculationStep,
    GstInvoiceInput,
    GstInvoiceOutput,
    GstLineItemInput,
    GstLineItemOutput,
    MultiStepWordProblemInput,
    MultiStepWordProblemOutput,
    NewRegimeIncomeTaxInput,
    NewRegimeIncomeTaxOutput,
    RebateMarginalReliefInput,
    RebateMarginalReliefOutput,
    RegimeComparisonInput,
    RegimeComparisonOutput,
    RegimeTaxSummary,
    SlabTaxBreakdown,
    TaskFamily,
)

__version__ = "0.1.0"

_TASK_DISPATCH: dict[TaskFamily, tuple[type[BaseModel], Callable[..., BaseModel]]] = {
    "new_regime_income_tax": (NewRegimeIncomeTaxInput, calculate_new_regime_tax),
    "regime_comparison": (RegimeComparisonInput, compare_regimes),
    "rebate_marginal_relief": (RebateMarginalReliefInput, calculate_rebate_and_marginal_relief),
    "gst_invoice": (GstInvoiceInput, calculate_gst_invoice),
    "multi_step_word_problem": (MultiStepWordProblemInput, calculate_word_problem),
}


def solve_task(
    task_family: TaskFamily,
    payload: dict[str, Any] | BaseModel,
    rules: TaxRules | None = None,
) -> BaseModel:
    """Validate input against the task family's Pydantic schema and run calculation."""
    if task_family not in _TASK_DISPATCH:
        raise ValueError(f"Unsupported task family: {task_family}")
    input_cls, solver_fn = _TASK_DISPATCH[task_family]
    validated_input = payload if isinstance(payload, input_cls) else input_cls.model_validate(payload)
    return solver_fn(validated_input, rules=rules)


__all__ = [
    "__version__",
    "CalculationStep",
    "GstInvoiceInput",
    "GstInvoiceOutput",
    "GstLineItemInput",
    "GstLineItemOutput",
    "MultiStepWordProblemInput",
    "MultiStepWordProblemOutput",
    "NewRegimeIncomeTaxInput",
    "NewRegimeIncomeTaxOutput",
    "RebateMarginalReliefInput",
    "RebateMarginalReliefOutput",
    "RegimeComparisonInput",
    "RegimeComparisonOutput",
    "RegimeTaxSummary",
    "SlabTaxBreakdown",
    "TaskFamily",
    "TaxRules",
    "calculate_gst_invoice",
    "calculate_new_regime_tax",
    "calculate_rebate_and_marginal_relief",
    "calculate_word_problem",
    "compare_regimes",
    "load_rules",
    "solve_task",
]
