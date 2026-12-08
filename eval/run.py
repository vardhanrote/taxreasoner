"""Evaluation runner for TaxReasoner benchmark and hard splits."""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from datagen.formatter import format_completion
from eval.parser import parse_response, score_prediction
from taxcalc import solve_task


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def _call_openai_chat(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "EMPTY",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _generate_completion_for_row(
    row: dict[str, Any],
    *,
    backend: str,
    predictions_map: dict[str, str] | None,
    base_url: str,
    model: str,
    api_key: str,
) -> str:
    if backend == "oracle":
        solved = solve_task(row["task_family"], row["input_payload"])
        return format_completion(row["task_family"], solved)
    if backend == "dummy_zero":
        return "<think>\nStep 1: Placeholder baseline.\n</think>\n<answer>\n{\"final_tax\": \"0.00\"}\n</answer>"
    if backend == "predictions":
        assert predictions_map is not None
        row_id = row["id"]
        if row_id not in predictions_map:
            raise KeyError(f"Missing prediction for id={row_id}")
        return predictions_map[row_id]
    if backend == "openai":
        return _call_openai_chat(
            base_url=base_url,
            model=model,
            system_prompt=row["system"],
            user_prompt=row["prompt"],
            api_key=api_key,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def evaluate_dataset(
    *,
    dataset_path: str | Path,
    backend: str = "oracle",
    predictions_path: str | Path | None = None,
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen3.5-2B",
    api_key: str = "EMPTY",
    limit: int | None = None,
) -> dict[str, Any]:
    """Run end-to-end parsing and scoring over a JSONL benchmark split."""
    rows = _load_jsonl(Path(dataset_path), limit=limit)
    predictions_map: dict[str, str] | None = None
    if backend == "predictions":
        if predictions_path is None:
            raise ValueError("predictions_path is required when backend='predictions'.")
        pred_rows = _load_jsonl(Path(predictions_path))
        predictions_map = {r["id"]: r["completion"] for r in pred_rows}

    per_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_scores: list[dict[str, Any]] = []

    for row in rows:
        raw_completion = _generate_completion_for_row(
            row,
            backend=backend,
            predictions_map=predictions_map,
            base_url=base_url,
            model=model,
            api_key=api_key,
        )
        parsed = parse_response(raw_completion)
        scored = score_prediction(parsed, row["ground_truth"], row["task_family"])
        entry = {
            "id": row["id"],
            "task_family": row["task_family"],
            "format_valid": scored.format_valid,
            "exact_match": scored.exact_match,
            "within_1_inr": scored.within_1_inr,
            "step_coverage": scored.step_coverage,
            "auxiliary_match": scored.auxiliary_match,
            "predicted_final_tax": str(scored.predicted_final_tax) if scored.predicted_final_tax is not None else None,
            "ground_truth_final_tax": str(scored.ground_truth_final_tax),
        }
        per_family[row["task_family"]].append(entry)
        all_scores.append(entry)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        aux_items = [x["auxiliary_match"] for x in items if x["auxiliary_match"] is not None]
        return {
            "n": n,
            "format_rate": round(sum(x["format_valid"] for x in items) / n, 4),
            "exact_accuracy": round(sum(x["exact_match"] for x in items) / n, 4),
            "within_1_inr_accuracy": round(sum(x["within_1_inr"] for x in items) / n, 4),
            "mean_step_coverage": round(sum(x["step_coverage"] for x in items) / n, 4),
            "aux_accuracy": round(sum(aux_items) / len(aux_items), 4) if aux_items else None,
        }

    return {
        "dataset": str(dataset_path),
        "backend": backend,
        "overall": _agg(all_scores),
        "by_family": {fam: _agg(items) for fam, items in sorted(per_family.items())},
        "samples": all_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TaxReasoner predictions.")
    parser.add_argument("--dataset", required=True, help="Path to bench.jsonl or hard.jsonl.")
    parser.add_argument(
        "--backend",
        choices=["oracle", "dummy_zero", "predictions", "openai"],
        default="oracle",
        help="Inference backend.",
    )
    parser.add_argument("--predictions", default=None, help="JSONL file with {id, completion} rows.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible base URL.")
    parser.add_argument("--model", default="Qwen3.5-2B", help="Model name for openai backend.")
    parser.add_argument("--api-key", default="EMPTY", help="API key for openai backend.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows to evaluate.")
    parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    args = parser.parse_args()

    report = evaluate_dataset(
        dataset_path=args.dataset,
        backend=args.backend,
        predictions_path=args.predictions,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        limit=args.limit,
    )
    summary = {k: v for k, v in report.items() if k != "samples"}
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
