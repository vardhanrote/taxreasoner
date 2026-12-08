"""Shared <think>/<answer> step parser and deterministic verifier."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, Field

from taxcalc import TaskFamily

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_STEP_SPLIT_RE = re.compile(r"(?:^|\n)\s*(?:Step\s+\d+[:.)]?|\d+[.)]|[-*])\s+", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?:₹|Rs\.?|INR)?\s*(-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
)
_FINAL_TAX_KV_RE = re.compile(
    r"(?:final_tax|final\s+tax|tax\s+payable|balance\s+tax\s+due|total\s+gst)\s*[:=]\s*"
    r"(?:₹|Rs\.?|INR)?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_REGIME_KV_RE = re.compile(
    r"(?:recommended_regime|cheaper\s+regime|recommended)\s*[:=]\s*[\"']?(new|old|equal)[\"']?",
    re.IGNORECASE,
)


class ParsedResponse(BaseModel):
    """Structured parse of a model's <think>/<answer> completion."""

    raw_text: str
    has_think_tag: bool
    has_answer_tag: bool
    format_valid: bool
    think_text: str = ""
    answer_text: str = ""
    think_steps: list[str] = Field(default_factory=list)
    extracted_think_numbers: list[Decimal] = Field(default_factory=list)
    predicted_final_tax: Decimal | None = None
    predicted_fields: dict[str, Any] = Field(default_factory=dict)


class ScoreResult(BaseModel):
    """Verification outcome comparing ParsedResponse against ground truth."""

    task_family: TaskFamily
    format_valid: bool
    exact_match: bool
    within_1_inr: bool
    abs_error: Decimal | None = None
    step_coverage: float
    auxiliary_match: bool | None = None
    predicted_final_tax: Decimal | None = None
    ground_truth_final_tax: Decimal


def parse_indian_number(text: str) -> Decimal | None:
    """Parse an Indian-formatted number (e.g. '₹12,75,000.50') into Decimal."""
    cleaned = re.sub(r"[₹,\s]", "", text)
    cleaned = re.sub(r"^(?:Rs\.?|INR)", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> list[Decimal]:
    """Extract all numeric values (supporting Indian comma grouping) from text."""
    results: list[Decimal] = []
    for match in _NUMBER_RE.finditer(text):
        val = parse_indian_number(match.group(1))
        if val is not None:
            results.append(val)
    return results


def _split_think_steps(think_text: str) -> list[str]:
    stripped = think_text.strip()
    if not stripped:
        return []
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) > 1:
        return lines
    parts = [p.strip() for p in _STEP_SPLIT_RE.split(stripped) if p.strip()]
    return parts if parts else [stripped]


def _parse_answer_block(answer_text: str) -> tuple[Decimal | None, dict[str, Any]]:
    stripped = answer_text.strip()
    if not stripped:
        return None, {}

    # 1. Try JSON object inside <answer>...</answer> (stripping optional markdown fences)
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                final_val = obj.get("final_tax")
                parsed_tax = parse_indian_number(str(final_val)) if final_val is not None else None
                return parsed_tax, obj
        except json.JSONDecodeError:
            pass

    # 2. Try key-value fallback (e.g. "final_tax: ₹184,080" or "Final Tax: Rs. 10,400")
    fields: dict[str, Any] = {}
    kv_match = _FINAL_TAX_KV_RE.search(stripped)
    parsed_tax = parse_indian_number(kv_match.group(1)) if kv_match else None
    reg_match = _REGIME_KV_RE.search(stripped)
    if reg_match:
        fields["recommended_regime"] = reg_match.group(1).lower()

    if parsed_tax is None:
        nums = extract_numbers(stripped)
        if nums:
            parsed_tax = nums[-1]

    return parsed_tax, fields


def parse_response(raw_text: str) -> ParsedResponse:
    """Parse <think>...</think> and <answer>...</answer> blocks from model output."""
    think_match = _THINK_RE.search(raw_text)
    answer_match = _ANSWER_RE.search(raw_text)

    has_think = think_match is not None
    has_answer = answer_match is not None
    think_text = think_match.group(1).strip() if think_match else ""
    answer_text = answer_match.group(1).strip() if answer_match else ""

    format_valid = bool(
        has_think
        and has_answer
        and think_text
        and answer_text
        and think_match.end() <= answer_match.start()  # type: ignore[union-attr]
    )

    think_steps = _split_think_steps(think_text) if think_text else []
    think_numbers = extract_numbers(think_text) if think_text else []
    pred_tax, pred_fields = _parse_answer_block(answer_text) if answer_text else (None, {})

    return ParsedResponse(
        raw_text=raw_text,
        has_think_tag=has_think,
        has_answer_tag=has_answer,
        format_valid=format_valid,
        think_text=think_text,
        answer_text=answer_text,
        think_steps=think_steps,
        extracted_think_numbers=think_numbers,
        predicted_final_tax=pred_tax,
        predicted_fields=pred_fields,
    )


def _gt_step_targets(ground_truth: dict[str, Any]) -> list[Decimal]:
    targets: list[Decimal] = []
    for step in ground_truth.get("steps", []):
        val = parse_indian_number(str(step.get("result", "")))
        if val is not None and val > 0:
            targets.append(val)
    return targets


def score_prediction(
    parsed: ParsedResponse,
    ground_truth: dict[str, Any],
    task_family: TaskFamily,
) -> ScoreResult:
    """Score a parsed response against deterministic `taxcalc` ground truth."""
    gt_tax = Decimal(str(ground_truth["final_tax"]))

    if parsed.predicted_final_tax is None:
        abs_error = None
        exact_match = False
        within_1 = False
    else:
        abs_error = abs(parsed.predicted_final_tax - gt_tax)
        exact_match = abs_error <= Decimal("0.05")
        within_1 = abs_error <= Decimal("1.00")

    targets = _gt_step_targets(ground_truth)
    if not targets:
        step_coverage = 1.0 if parsed.format_valid else 0.0
    else:
        matched = sum(
            1
            for target in targets
            if any(abs(num - target) <= Decimal("1.00") for num in parsed.extracted_think_numbers)
        )
        step_coverage = matched / len(targets)

    aux_match: bool | None = None
    if task_family == "regime_comparison":
        pred_reg = parsed.predicted_fields.get("recommended_regime")
        aux_match = (str(pred_reg).lower() == str(ground_truth.get("recommended_regime")).lower()) if pred_reg else False
    elif task_family == "gst_invoice":
        if "total_igst" in parsed.predicted_fields:
            pred_igst = parse_indian_number(str(parsed.predicted_fields["total_igst"]))
            gt_igst = Decimal(str(ground_truth["total_igst"]))
            aux_match = pred_igst is not None and abs(pred_igst - gt_igst) <= Decimal("0.05")

    return ScoreResult(
        task_family=task_family,
        format_valid=parsed.format_valid,
        exact_match=exact_match,
        within_1_inr=within_1,
        abs_error=abs_error,
        step_coverage=round(step_coverage, 4),
        auxiliary_match=aux_match,
        predicted_final_tax=parsed.predicted_final_tax,
        ground_truth_final_tax=gt_tax,
    )
