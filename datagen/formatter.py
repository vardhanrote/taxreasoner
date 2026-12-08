"""Canonical <think>/<answer> formatter for TaxReasoner ground-truth traces."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from taxcalc import TaskFamily


def _json_safe(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def extract_answer_payload(task_family: TaskFamily, output: BaseModel) -> dict[str, Any]:
    """Extract canonical answer dictionary for a solved task output."""
    dumped = _json_safe(output.model_dump())
    payload: dict[str, Any] = {
        "task_family": task_family,
        "final_tax": dumped["final_tax"],
    }
    if task_family == "regime_comparison":
        payload["recommended_regime"] = dumped["recommended_regime"]
        payload["new_regime_tax"] = dumped["new_regime_result"]["final_tax"]
        payload["old_regime_tax"] = dumped["old_regime_result"]["final_tax"]
        payload["tax_savings"] = dumped["tax_savings"]
    elif task_family == "gst_invoice":
        payload["supply_type"] = dumped["supply_type"]
        payload["total_cgst"] = dumped["total_cgst"]
        payload["total_sgst"] = dumped["total_sgst"]
        payload["total_igst"] = dumped["total_igst"]
        payload["invoice_total"] = dumped["invoice_total"]
    elif task_family == "multi_step_word_problem":
        payload["total_tax_liability"] = dumped["total_tax_liability"]
        payload["balance_tax_due"] = dumped["balance_tax_due"]
        payload["refund_due"] = dumped["refund_due"]
    return payload


def format_completion(task_family: TaskFamily, output: BaseModel) -> str:
    """Format a TaxReasoner output into canonical <think>...</think><answer>...</answer>."""
    think_lines: list[str] = []
    for step in output.steps:  # type: ignore[attr-defined]
        cite = f" [{step.citation}]" if step.citation else ""
        formula = f" Formula: {step.formula}." if step.formula else ""
        inputs_txt = (
            " Inputs: " + ", ".join(f"{k}={v}" for k, v in step.inputs.items()) + "."
            if step.inputs
            else ""
        )
        think_lines.append(
            f"Step {step.step_number} ({step.name}): {step.description}{inputs_txt}{formula} "
            f"Result = {step.result}.{cite}"
        )

    answer_payload = extract_answer_payload(task_family, output)
    return (
        "<think>\n"
        + "\n".join(think_lines)
        + "\n</think>\n<answer>\n"
        + json.dumps(answer_payload, ensure_ascii=False)
        + "\n</answer>"
    )
