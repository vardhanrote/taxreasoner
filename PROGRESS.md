# TaxReasoner Progress Log

## Milestone 1: Project Scaffold & Verified FY 2026-27 Tax Rules (Completed)

- Created project scaffold at `C:\Users\ADMIN\.gemini\antigravity\scratch\taxreasoner`:
  - `pyproject.toml`: Python >=3.11 package configuration (`pyyaml`, `pydantic`, `pytest`, `ruff`) with `taxcalc.rules/*.yaml` packaged.
  - `taxcalc/__init__.py` & `taxcalc/rules/__init__.py`: Package layout.
  - `taxcalc/rules/fy2026_27.yaml`: Machine-readable Indian Income Tax & GST rules for **FY 2026-27 (Tax Year 2026-27 / AY 2027-28)**.
- Verified official rules and cited sources:
  - **Direct Tax**: **Income-tax Act, 2025** (effective April 1, 2026) and **Finance Act, 2026** (Union Budget 2026-27):
    - Default New Tax Regime (Section 202(1)): 7 slabs (0% up to ₹4L, 5% ₹4L–₹8L, 10% ₹8L–₹12L, 15% ₹12L–₹16L, 20% ₹16L–₹20L, 25% ₹20L–₹24L, 30% >₹24L).
    - Standard deduction ₹75,000 (Section 19), resident rebate up to ₹60,000 for taxable income ≤₹12L with marginal relief (Section 156; effective zero-tax salary ₹12.75L), employer NPS up to 14% (Section 124(2)), family pension deduction up to ₹25,000 (Section 93(1)(d)).
    - Optional Old Tax Regime slabs (general, senior 60–79, super senior 80+), Chapter VIII deductions (Sections 123, 124, 126, 153), ₹50,000 standard deduction, ₹12,500 rebate up to ₹5L, Rule 279 HRA exemption (8 metro cities at 50%), self-occupied home loan interest cap ₹2,00,000.
    - Capital gains & presumptive taxation: STCG 20% (Section 196), general LTCG 12.5% (Section 197), listed equity LTCG 12.5% above ₹1.25L exemption (Section 198), Section 44ADA/44AD presumptive rules, surcharge tiers with marginal relief & 4% Health and Education Cess.
  - **Indirect Tax (GST 2.0)**: **56th GST Council Meeting** (Sept 3, 2025; effective Sept 22, 2025), **CBIC Notifications No. 9/2025, 10/2025, 15/2025-Central Tax (Rate)** (dated Sept 17, 2025), **Notification No. 19/2025-CT** (tobacco/pan masala 40% & RSP/MRP valuation effective Feb 1, 2026), and **57th GST Council Meeting** (Oct 8, 2026):
    - Simplified slab architecture phasing out 12% and 28% tiers: **0% (Nil)**, **0.25%** (rough/industrial diamonds), **3%** (precious metals/jewelry), **5% (Merit)**, **18% (Standard)**, **40% (Demerit/Luxury)**.
    - Composition scheme turnover thresholds (₹1.5 crore / ₹75 lakh goods; ₹50 lakh services) and CGST/SGST/IGST split rules.

## Milestone 2: Deterministic Calculator & Specification (`SPEC.md`) (Completed)

- Recorded project architecture and downstream targets in `SPEC.md`:
  - **5 Task Families**: `new_regime_income_tax`, `regime_comparison`, `rebate_marginal_relief`, `gst_invoice`, `multi_step_word_problem`.
  - **Dataset Split Sizes**: ~3k SFT / ~8k GRPO / 500 held-out bench / 100 hard.
  - **Model Choices**: `Qwen3.5-2B` (primary), `Qwen3.5-0.8B` (draft), `Qwen3.5-9B` (baseline).
  - **API Endpoints**: `POST /v1/solve`, `POST /v1/check`.
- Implemented `taxcalc/` driven strictly by `taxcalc/rules/fy2026_27.yaml`:
  - `taxcalc/loader.py`: Typed Pydantic rule models and cached `load_rules("2026-27")`.
  - `taxcalc/models.py`: Pydantic input/output schemas for all 5 task families, returning auditable intermediate `steps` (`CalculationStep`), detailed breakdowns, and `final_tax`.
  - `taxcalc/engine.py`: Shared deterministic calculation primitives (progressive slabs, Rule 279 HRA, Section 156 rebate & marginal relief, surcharge & marginal relief with 15% special-rate cap, 4% cess).
  - `taxcalc/income_tax.py`: Task Families 1, 2, 3, and 5 calculators.
  - `taxcalc/gst.py`: Task Family 4 multi-line GST 2.0 invoice calculator with CGST/SGST vs IGST split and validation against phased-out 12%/28% slabs.
  - `taxcalc/__init__.py`: Public exports and unified `solve_task(task_family, payload)` dispatcher.

## Milestone 3: Calculator Unit Tests (Completed)

- Created 43 unit tests in `taxcalc/tests/` (`pyproject.toml` `testpaths = ["taxcalc/tests"]`):
  - `taxcalc/tests/test_rules_and_models.py` (8 tests): Rule loading, source citations, validation errors, `solve_task` dispatcher.
  - `taxcalc/tests/test_income_tax_regimes.py` (13 tests): New regime slabs, 14% employer NPS, family pension, non-resident exclusions, Rule 279 metro HRA, senior/super-senior Old Regime slabs, and Old vs New comparisons.
  - `taxcalc/tests/test_rebate_and_marginal_relief.py` (11 tests): ₹12L Sec 156 rebate cliff, ₹12,00,001 / ₹12,10,000 / ₹12,70,000 / ₹12,75,000 marginal relief boundaries, exclusion of STCG 196 / LTCG 198, Old Regime ₹5L cliff, and surcharge marginal relief at ₹51L, ₹1.01Cr, ₹5.01Cr plus 15% capital gains surcharge cap.
  - `taxcalc/tests/test_gst_invoice.py` (5 tests): Intra-state CGST/SGST, inter-state IGST, exempt items, discounts, 0.25%/3%/5%/18%/40% slabs, and rejection of phased-out 12%/28% slabs.
  - `taxcalc/tests/test_word_problems.py` (6 tests): Section 44ADA/44AD presumptive rules, actual expenses mode, mixed salary/freelance/capital gains, and TDS/TCS/advance tax offsets & refunds.
- Verified `python -m pytest -v`: **43 passed (100%)**.

## Milestone 4: Data Generator & Evaluation Harness (Completed)

- Implemented `datagen/` package:
  - `datagen/sampler.py`: Seeded, difficulty-aware (`standard` vs. `hard`) profile samplers across all 5 task families, validated and solved via `taxcalc.solve_task`.
  - `datagen/templates.py`: Strictly disjoint `TRAIN_TEMPLATES` (used for `sft` and `grpo`) and `HELDOUT_TEMPLATES` (used for `bench` and `hard`) across `₹`, `Rs.`, and `INR` formatting styles.
  - `datagen/formatter.py`: Canonical `<think>...</think><answer>...</answer>` trace and JSON answer payload formatter.
  - `datagen/generate.py`: Stratified split generator CLI (`--sft 3000 --grpo 8000 --bench 500 --hard 100` defaults) emitting JSONL files and `manifest.json`.
- Implemented `eval/` package:
  - `eval/parser.py`: Shared `<think>/<answer>` step parser (`parse_response`, `parse_indian_number`, `score_prediction`) supporting Indian comma grouping (`₹12,75,000`), JSON and key-value answer parsing, intermediate step coverage, and auxiliary field checks.
  - `eval/run.py`: CLI and library evaluation runner supporting `oracle`, `dummy_zero`, `predictions`, and `openai` HTTP inference backends with overall and per-family reporting.
- Added tests and verified on a small sample (`data_sample/`):
  - `datagen/tests/test_datagen.py` (3 tests) & `eval/tests/test_eval_parser.py` (5 tests).
  - `python -m pytest -v`: **51 passed in 19.21s** across `taxcalc/tests`, `datagen/tests`, and `eval/tests`.
  - Sample run (`--sft 50 --grpo 50 --bench 25 --hard 10`): `eval.run --backend oracle` achieved `1.0` format rate, `1.0` exact accuracy, `1.0` step coverage, and `1.0` aux accuracy on both `bench.jsonl` (`n=25`) and `hard.jsonl` (`n=10`); `dummy_zero` scored `0.24` exact accuracy and `0.0` step coverage on `bench.jsonl`.

## Milestone 5A: GRPO Verifiable Rewards (Completed)

- Implemented `train/rewards.py` (re-exported via `train/__init__.py`) reusing `eval.parser.parse_response` and `eval.parser.score_prediction`:
  - `RewardConfig` & `RewardBreakdown`: Configurable weights and breakdown across 4 verifiable reward components:
    1. **Exact answer within ₹1** (`exact_weight = 1.0` when `abs(predicted_final_tax - ground_truth_final_tax) <= 1.00`).
    2. **Intermediate partial credit** (`partial_credit_weight = 0.5 * step_coverage`, gated by non-empty `<think>` reasoning).
    3. **Gated format reward** (`format_weight = 0.25`, awarded only when `<think>...</think><answer>...</answer>` structure is valid, `final_tax` is parseable, and `answer_or_steps` / configured gate passes to prevent tag-spamming).
    4. **Length penalty** (`0.0` up to `soft_max_chars=2400`, ramping linearly to `-max_length_penalty=-0.5` at `hard_max_chars=4800`).
  - `grpo_reward_fn`: TRL `GRPOTrainer`-compatible batch callable supporting raw strings and conversational message lists.
- Added `tests/test_rewards.py` (8 tests) and updated `pyproject.toml`.
- Verified `python -m pytest tests/test_rewards.py -v` (**8 passed in 2.92s**) and full `python -m pytest -v` (**59 passed in 2.54s**).

## Milestone 5B-1: SFT Training Script (`train/sft.py`) (Completed)

- Implemented `train/sft.py` for Unsloth 4-bit QLoRA supervised fine-tuning:
  - `SftConfig` (Pydantic): Supports `--model-size` presets for `0.8B` (`Qwen/Qwen3.5-0.8B`) and `2B` (`Qwen/Qwen3.5-2B`) plus `--model-name` override, `load_in_4bit=True`, LoRA rank `16–32` across attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP (`gate_proj`, `up_proj`, `down_proj`) projections, `1–2` epochs, and W&B logging (`--wandb-project`, `--wandb-run-name`, `--no-wandb`).
  - Lazy-imports `torch`, `datasets`, `trl`, and `unsloth` so `--dry-run` validates CLI config and inspects `messages` schema in `sft.jsonl` on CPU without GPU dependencies.
- Verified:
  - `python -m py_compile train/sft.py` (exit code 0).
  - `python -m train.sft --dry-run --dataset data_sample/sft.jsonl --model-size 2B --lora-r 32 --epochs 1.5` and `--model-size 0.8B --lora-r 16 --epochs 2` (both passed, inspecting 50 rows across all 5 task families).

## Upcoming Milestones

- [ ] **Milestone 5B-2**: GRPO training script (`train/grpo.py`) and full dataset generation (~3k SFT / ~8k GRPO / 500 held-out bench / 100 hard)
- [ ] **Milestone 6**: API service (`POST /v1/solve`, `POST /v1/check`)
