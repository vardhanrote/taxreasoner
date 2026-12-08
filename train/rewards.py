"""GRPO reward functions for TaxReasoner built on the shared <think>/<answer> parser."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval.parser import parse_response, score_prediction
from taxcalc import TaskFamily


class RewardConfig(BaseModel):
    """Hyperparameters for verifiable TaxReasoner GRPO rewards."""

    model_config = ConfigDict(frozen=True)

    exact_weight: float = Field(default=1.0, ge=0.0)
    partial_credit_weight: float = Field(default=0.5, ge=0.0)
    format_weight: float = Field(default=0.25, ge=0.0)
    max_length_penalty: float = Field(default=0.5, ge=0.0)

    soft_max_chars: int = Field(default=2400, gt=0)
    hard_max_chars: int = Field(default=4800, gt=0)

    format_gate_mode: Literal["answer_or_steps", "exact_only", "parseable_answer"] = (
        "answer_or_steps"
    )
    min_step_coverage_for_format: float = Field(default=0.2, ge=0.0, le=1.0)


class RewardBreakdown(BaseModel):
    """Component-level and total scalar reward for a single completion."""

    model_config = ConfigDict(frozen=True)

    exact_reward: float
    partial_credit_reward: float
    format_reward: float
    length_penalty: float
    total_reward: float

    format_valid: bool
    within_1_inr: bool
    step_coverage: float
    completion_chars: int


def _extract_completion_text(completion: str | list[dict[str, Any]]) -> str:
    """Support both raw string completions and TRL conversational message lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def _compute_length_penalty(num_chars: int, config: RewardConfig) -> float:
    """Compute non-positive linear length penalty beyond soft_max_chars."""
    if num_chars <= config.soft_max_chars or config.max_length_penalty == 0.0:
        return 0.0
    span = max(1, config.hard_max_chars - config.soft_max_chars)
    excess_ratio = min(1.0, (num_chars - config.soft_max_chars) / span)
    return round(-config.max_length_penalty * excess_ratio, 6)


def compute_reward(
    completion: str | list[dict[str, Any]],
    ground_truth: dict[str, Any],
    task_family: TaskFamily,
    *,
    config: RewardConfig | None = None,
    completion_length_override: int | None = None,
) -> RewardBreakdown:
    """Compute exact-within-₹1, partial-step, gated-format, and length rewards."""
    cfg = config or RewardConfig()
    text = _extract_completion_text(completion)
    parsed = parse_response(text)
    scored = score_prediction(parsed, ground_truth, task_family)

    # 1. Exact answer within ₹1
    exact_reward = cfg.exact_weight if scored.within_1_inr else 0.0

    # 2. Intermediate partial credit (from <think> step coverage against ground-truth steps)
    partial_credit = (
        round(cfg.partial_credit_weight * scored.step_coverage, 6)
        if parsed.has_think_tag and parsed.think_text
        else 0.0
    )

    # 3. Gated format reward (prevents reward hacking on empty/nonsense tags)
    has_parseable_structure = parsed.format_valid and parsed.predicted_final_tax is not None
    if not has_parseable_structure:
        gate_open = False
    elif cfg.format_gate_mode == "exact_only":
        gate_open = scored.within_1_inr
    elif cfg.format_gate_mode == "parseable_answer":
        gate_open = True
    else:  # "answer_or_steps"
        gate_open = scored.within_1_inr or (
            scored.step_coverage >= cfg.min_step_coverage_for_format
        )
    format_reward = cfg.format_weight if gate_open else 0.0

    # 4. Length penalty (0 up to soft_max_chars, ramps to -max_length_penalty)
    char_len = completion_length_override if completion_length_override is not None else len(text)
    length_penalty = _compute_length_penalty(char_len, cfg)

    total = round(exact_reward + partial_credit + format_reward + length_penalty, 6)
    return RewardBreakdown(
        exact_reward=exact_reward,
        partial_credit_reward=partial_credit,
        format_reward=format_reward,
        length_penalty=length_penalty,
        total_reward=total,
        format_valid=parsed.format_valid,
        within_1_inr=scored.within_1_inr,
        step_coverage=scored.step_coverage,
        completion_chars=char_len,
    )


def grpo_reward_fn(
    completions: list[str | list[dict[str, Any]]],
    ground_truth: list[dict[str, Any]],
    task_family: list[TaskFamily],
    *,
    config: RewardConfig | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function returning scalar floats."""
    if not (len(completions) == len(ground_truth) == len(task_family)):
        raise ValueError(
            "completions, ground_truth, and task_family must have identical batch lengths."
        )
    lengths = kwargs.get("completion_lengths")
    rewards: list[float] = []
    for idx, (comp, gt, fam) in enumerate(zip(completions, ground_truth, task_family)):
        len_override = int(lengths[idx]) if lengths is not None else None
        breakdown = compute_reward(
            comp,
            gt,
            fam,
            config=config,
            completion_length_override=len_override,
        )
        rewards.append(breakdown.total_reward)
    return rewards
