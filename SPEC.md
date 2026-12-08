# TaxReasoner Specification (`SPEC.md`)

**FY Scope:** Indian Income Tax & GST — FY 2026-27 (Tax Year 2026-27 / AY 2027-28)  
**Governing Rules Source:** `taxcalc/rules/fy2026_27.yaml` (Income-tax Act, 2025; Finance Act, 2026; GST 2.0 via 56th & 57th GST Council Meetings and CBIC Notifications 9/2025, 10/2025, 15/2025, 19/2025-CT)

---

## 1. Task Families (All 5)

| # | Canonical ID | Description | Key Outputs |
|---|---|---|---|
| 1 | `new_regime_income_tax` | Income tax under default New Regime (Sec 202(1)): salary, pension, family pension, FD/savings interest, other income, employer NPS (14% cap u/s 124(2)), Sec 19 standard deduction, Sec 156 rebate, surcharge, 4% cess. | Intermediate `steps`, `slab_breakdown`, deductions, `final_tax` (incl. cess). |
| 2 | `regime_comparison` | Old vs. New regime choice on the same taxpayer profile plus Old-regime exemptions/deductions (Rule 279 HRA across 8 metro cities, Sec 24(b) home loan interest, 80C/Sec 123, 80CCD(1B)/Sec 124, 80D/Sec 126, 80TTA/80TTB/Sec 153). | Intermediate `steps`, `new_regime_result`, `old_regime_result`, `recommended_regime`, `tax_savings`, `final_tax`. |
| 3 | `rebate_marginal_relief` | Edge cases for Sec 156 (87A) rebate cliff around ₹12,00,000 (and ₹5,00,000 Old), special-rate capital gains exclusion (Sec 196 STCG 20% / Sec 198 LTCG 12.5%), and surcharge marginal relief at ₹50L / ₹1Cr / ₹2Cr / ₹5Cr (with 15% cap on special rates). | Intermediate `steps`, `rebate_applied`, `rebate_marginal_relief`, `surcharge_marginal_relief`, `final_tax`. |
| 4 | `gst_invoice` | Multi-line GST 2.0 invoice computation across 0% (exempt), 0.25%, 3%, 5%, 18%, and 40% slabs (rejecting phased-out 12% and 28% rates) with intra-state (CGST + SGST) vs. inter-state (IGST) split. | Intermediate `steps`, per-line breakdown, `supply_type`, `total_cgst`, `total_sgst`, `total_igst`, `final_tax`, `invoice_total`. |
| 5 | `multi_step_word_problem` | Multi-step mixed-income word problems combining salary, freelance (Sec 44ADA), business (Sec 44AD), interest, capital gains (Sec 196/198), regime deductions, and prepaid taxes (TDS, TCS, advance tax). | Intermediate `steps`, `income_heads`, `total_tax_liability`, `total_prepaid_taxes`, `balance_tax_due`, `refund_due`, `final_tax`. |

---

## 2. Dataset Split Sizes

- **SFT Training Split:** ~3,000 examples (`~3k SFT`)
- **GRPO RL Split:** ~8,000 examples (`~8k GRPO`)
- **Held-Out Benchmark Split:** 500 examples (`500 held-out bench`)
- **Hard Edge-Case Split:** 100 examples (`100 hard`)

---

## 3. Model Choices

- **Primary Policy / Fine-Tuned Model:** `Qwen3.5-2B`
- **Draft / Speculative Decoding Model:** `Qwen3.5-0.8B` (`Qwen3.5-0.8B draft`)
- **Comparison Baseline Model:** `Qwen3.5-9B` (`Qwen3.5-9B baseline`)

---

## 4. API Endpoints

- **`POST /v1/solve`** — Solves a structured or natural-language tax problem across any of the 5 task families, returning reasoning trace, deterministic intermediate steps, and `final_tax`.
- **`POST /v1/check`** — Verifies a candidate solution/reasoning trace against the deterministic `taxcalc` ground-truth engine (`taxcalc/rules/fy2026_27.yaml`) and reports step-level and final-answer correctness.
