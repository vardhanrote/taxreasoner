"""Profile samplers for all 5 TaxReasoner task families (FY 2026-27)."""

from __future__ import annotations

import random
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel

from taxcalc import (
    GstInvoiceInput,
    GstLineItemInput,
    MultiStepWordProblemInput,
    NewRegimeIncomeTaxInput,
    RegimeComparisonInput,
    RebateMarginalReliefInput,
    TaskFamily,
)

Difficulty = Literal["standard", "hard"]

INDIAN_STATES = [
    "Maharashtra",
    "Karnataka",
    "Delhi",
    "Tamil Nadu",
    "Gujarat",
    "Telangana",
    "West Bengal",
    "Rajasthan",
    "Uttar Pradesh",
    "Kerala",
]

METRO_CITIES = [
    "Delhi",
    "Mumbai",
    "Kolkata",
    "Chennai",
    "Bengaluru",
    "Hyderabad",
    "Pune",
    "Ahmedabad",
]

NON_METRO_CITIES = [
    "Jaipur",
    "Lucknow",
    "Indore",
    "Kochi",
    "Chandigarh",
    "Bhubaneswar",
    "Nagpur",
    "Surat",
]

GST_CATALOG: list[dict[str, Any]] = [
    {"description": "Individual Health Insurance Policy", "slab_id": "nil", "gst_rate": Decimal("0.00"), "is_exempt": True, "price_range": (8000, 45000)},
    {"description": "Individual Term Life Insurance", "slab_id": "nil", "gst_rate": Decimal("0.00"), "is_exempt": True, "price_range": (6000, 35000)},
    {"description": "UHT Milk & Fresh Produce", "slab_id": "nil", "gst_rate": Decimal("0.00"), "is_exempt": True, "price_range": (500, 5000)},
    {"description": "Rough Industrial Diamonds", "slab_id": "special_diamonds", "gst_rate": Decimal("0.0025"), "is_exempt": False, "price_range": (50000, 300000)},
    {"description": "Gold & Silver Jewellery", "slab_id": "special_precious_metals", "gst_rate": Decimal("0.03"), "is_exempt": False, "price_range": (25000, 250000)},
    {"description": "Household Soaps & Toothpaste Pack", "slab_id": "merit", "gst_rate": Decimal("0.05"), "is_exempt": False, "price_range": (250, 4000)},
    {"description": "Agricultural Tractor Spare Parts", "slab_id": "merit", "gst_rate": Decimal("0.05"), "is_exempt": False, "price_range": (2000, 30000)},
    {"description": "Footwear & Leather Goods", "slab_id": "merit", "gst_rate": Decimal("0.05"), "is_exempt": False, "price_range": (1200, 8000)},
    {"description": "Split Air Conditioner", "slab_id": "standard", "gst_rate": Decimal("0.18"), "is_exempt": False, "price_range": (28000, 65000)},
    {"description": "Cement & Construction Hardware", "slab_id": "standard", "gst_rate": Decimal("0.18"), "is_exempt": False, "price_range": (400, 12000)},
    {"description": "IT Consulting Services", "slab_id": "standard", "gst_rate": Decimal("0.18"), "is_exempt": False, "price_range": (15000, 150000)},
    {"description": "Aerated & Caffeinated Beverages", "slab_id": "demerit", "gst_rate": Decimal("0.40"), "is_exempt": False, "price_range": (1000, 18000)},
    {"description": "Luxury Motorcycle (>350cc) Accessories", "slab_id": "demerit", "gst_rate": Decimal("0.40"), "is_exempt": False, "price_range": (12000, 95000)},
]


def _round_k(rng: random.Random, low_k: int, high_k: int, step_k: int = 5) -> Decimal:
    return Decimal(rng.randrange(low_k, high_k + 1, step_k) * 1000)


def sample_new_regime_profile(rng: random.Random, difficulty: Difficulty) -> NewRegimeIncomeTaxInput:
    """Sample a Family 1 profile (New Regime salaried/pension/interest/NPS)."""
    has_pension = rng.random() < 0.15
    gross_salary = Decimal("0") if has_pension else _round_k(rng, 450, 3600, 25)
    pension = _round_k(rng, 300, 1200, 25) if has_pension else Decimal("0")
    salary_base = gross_salary if gross_salary > 0 else pension
    basic_plus_da = (salary_base * Decimal(rng.choice(["0.40", "0.45", "0.50"]))).quantize(Decimal("1"))

    if difficulty == "hard":
        # Push near 12.75L or >50L surcharge + family pension + capped NPS
        if rng.random() < 0.5:
            gross_salary = Decimal(rng.randint(1275000, 1345000))
            pension = Decimal("0")
            basic_plus_da = (gross_salary * Decimal("0.50")).quantize(Decimal("1"))
        else:
            gross_salary = _round_k(rng, 4800, 7500, 50)
            basic_plus_da = (gross_salary * Decimal("0.45")).quantize(Decimal("1"))

    use_nps = gross_salary > 0 and rng.random() < (0.75 if difficulty == "hard" else 0.50)
    nps_pct = Decimal(rng.choice(["0.08", "0.10", "0.14", "0.16"])) if use_nps else Decimal("0")
    employer_nps = (basic_plus_da * nps_pct).quantize(Decimal("1"))
    family_pension = _round_k(rng, 30, 150, 15) if rng.random() < 0.25 else Decimal("0")
    fd_interest = _round_k(rng, 10, 250, 5)
    savings_interest = _round_k(rng, 0, 40, 2)
    other_income = _round_k(rng, 0, 150, 10) if rng.random() < 0.35 else Decimal("0")
    residency = "non_resident" if (difficulty == "hard" and rng.random() < 0.20) else "resident_individual"

    return NewRegimeIncomeTaxInput(
        gross_salary=gross_salary,
        pension=pension,
        family_pension=family_pension,
        fd_interest=fd_interest,
        savings_interest=savings_interest,
        other_income=other_income,
        basic_plus_da=basic_plus_da if employer_nps > 0 else Decimal("0"),
        employer_nps_contribution=employer_nps,
        residency=residency,
    )


def sample_regime_comparison_profile(rng: random.Random, difficulty: Difficulty) -> RegimeComparisonInput:
    """Sample a Family 2 profile (Old vs New comparison with 80C/80D/HRA/home loan)."""
    age = rng.choice([28, 35, 44, 55, 64, 72, 83]) if difficulty == "hard" else rng.randint(25, 68)
    is_retired = age >= 65 and rng.random() < 0.45
    gross_salary = Decimal("0") if is_retired else _round_k(rng, 900, 3200, 25)
    pension = _round_k(rng, 500, 1400, 25) if is_retired else Decimal("0")
    basic_plus_da = ((gross_salary + pension) * Decimal("0.50")).quantize(Decimal("1"))

    city = rng.choice(METRO_CITIES + NON_METRO_CITIES)
    if difficulty == "hard":
        # Test newly added Rule 279 metro cities (Bengaluru, Hyderabad, Pune, Ahmedabad)
        city = rng.choice(["Bengaluru", "Hyderabad", "Pune", "Ahmedabad", "Jaipur"])

    hra_received = (basic_plus_da * Decimal("0.40")).quantize(Decimal("1")) if gross_salary > 0 and rng.random() < 0.70 else Decimal("0")
    actual_rent_paid = (basic_plus_da * Decimal(rng.choice(["0.35", "0.50", "0.60"]))).quantize(Decimal("1")) if hra_received > 0 else Decimal("0")
    employer_nps = (basic_plus_da * Decimal(rng.choice(["0.00", "0.10", "0.14"]))).quantize(Decimal("1")) if gross_salary > 0 else Decimal("0")

    return RegimeComparisonInput(
        gross_salary=gross_salary,
        basic_plus_da=basic_plus_da,
        pension=pension,
        fd_interest=_round_k(rng, 10, 180, 5),
        savings_interest=_round_k(rng, 5, 35, 5),
        employer_nps_contribution=employer_nps,
        employer_type=rng.choice(["private_sector", "central_government"]),
        age=age,
        residency="non_resident" if (difficulty == "hard" and rng.random() < 0.15) else "resident_individual",
        hra_received=hra_received,
        actual_rent_paid=actual_rent_paid,
        city=city,
        home_loan_interest_self_occupied=_round_k(rng, 0, 240, 20),
        sec_123_80c_investments=_round_k(rng, 50, 180, 10),
        sec_124_80ccd1b_nps_self=_round_k(rng, 0, 60, 10),
        sec_126_80d_self_family=_round_k(rng, 15, 55, 5),
        sec_126_80d_parents=_round_k(rng, 0, 55, 5),
        parents_senior_citizen=rng.random() < 0.55,
    )


def sample_rebate_marginal_relief_profile(rng: random.Random, difficulty: Difficulty) -> RebateMarginalReliefInput:
    """Sample a Family 3 edge-case profile around ₹12L rebate or surcharge cliffs."""
    regime = "old" if rng.random() < 0.25 else "new"
    scenario = rng.choice(["rebate_12l", "rebate_with_cg", "surcharge_50l", "surcharge_1cr", "surcharge_2cr"])
    if regime == "old" and scenario in ("rebate_12l", "rebate_with_cg"):
        taxable = Decimal(rng.choice([495000, 500000, 505000, 510000, 5010000]))
        return RebateMarginalReliefInput(taxable_income=taxable, regime="old", age=rng.choice([35, 65]))

    if scenario == "rebate_12l":
        delta = rng.randint(0, 72000) if difficulty == "hard" else rng.choice([0, 5000, 10000, 25000, 50000, 75000])
        taxable = Decimal(1200000 + delta)
        return RebateMarginalReliefInput(taxable_income=taxable, regime="new")

    if scenario == "rebate_with_cg":
        normal = _round_k(rng, 700, 1150, 25)
        use_stcg = rng.random() < 0.5
        stcg = _round_k(rng, 50, 250, 25) if use_stcg else Decimal("0")
        ltcg = _round_k(rng, 150, 350, 25) if not use_stcg else Decimal("0")
        return RebateMarginalReliefInput(
            taxable_income=normal,
            stcg_sec_196=stcg,
            ltcg_sec_198=ltcg,
            regime="new",
        )

    threshold_map = {
        "surcharge_50l": (5000000, 180000),
        "surcharge_1cr": (10000000, 250000),
        "surcharge_2cr": (20000000, 400000),
    }
    base, span = threshold_map[scenario]
    taxable = Decimal(base + rng.randrange(10000, span + 1, 10000))
    ltcg = _round_k(rng, 0, 500, 100) if difficulty == "hard" and rng.random() < 0.4 else Decimal("0")
    return RebateMarginalReliefInput(
        taxable_income=taxable,
        ltcg_sec_198=ltcg,
        regime=regime,
    )


def sample_gst_invoice_profile(rng: random.Random, difficulty: Difficulty) -> GstInvoiceInput:
    """Sample a Family 4 multi-line GST 2.0 invoice."""
    supplier_state = rng.choice(INDIAN_STATES)
    if rng.random() < 0.5:
        buyer_state = supplier_state
    else:
        other_states = [s for s in INDIAN_STATES if s != supplier_state]
        buyer_state = rng.choice(other_states)

    n_items = rng.randint(3, 4) if difficulty == "hard" else 3
    chosen = rng.sample(GST_CATALOG, k=n_items)
    # Ensure at least one exempt item often appears in hard/standard invoices
    if difficulty == "hard" and not any(item["is_exempt"] for item in chosen):
        chosen[0] = GST_CATALOG[0]

    line_items: list[GstLineItemInput] = []
    for entry in chosen:
        qty = Decimal(rng.randint(1, 5))
        unit_price = Decimal(rng.randrange(entry["price_range"][0], entry["price_range"][1] + 1, 100))
        gross = qty * unit_price
        discount = Decimal("0")
        if difficulty == "hard" and rng.random() < 0.45 and gross >= 1000:
            discount = Decimal(rng.randrange(100, min(int(gross // 5), 2000) + 1, 50))
        line_items.append(
            GstLineItemInput(
                description=entry["description"],
                quantity=qty,
                unit_price=unit_price,
                discount=discount,
                gst_rate=entry["gst_rate"],
                slab_id=entry["slab_id"],
                is_exempt=entry["is_exempt"],
            )
        )

    return GstInvoiceInput(
        supplier_state=supplier_state,
        buyer_state=buyer_state,
        line_items=line_items,
    )


def sample_word_problem_profile(rng: random.Random, difficulty: Difficulty) -> MultiStepWordProblemInput:
    """Sample a Family 5 multi-step mixed-income word problem."""
    regime: Literal["new", "old"] = "old" if (difficulty == "hard" and rng.random() < 0.35) else "new"
    include_salary = rng.random() < 0.45
    gross_salary = _round_k(rng, 600, 1800, 25) if include_salary else Decimal("0")
    basic_plus_da = (gross_salary * Decimal("0.50")).quantize(Decimal("1")) if include_salary else Decimal("0")

    use_44ad = rng.random() < 0.30
    if use_44ad:
        freelance_gross = Decimal("0")
        freelance_cash = Decimal("0")
        digital_to = _round_k(rng, 2000, 12000, 100)
        cash_to = _round_k(rng, 100, 500, 50)
    else:
        freelance_gross = _round_k(rng, 1200, 6800, 100)
        freelance_cash = (freelance_gross * Decimal("0.02")).quantize(Decimal("1"))
        digital_to = Decimal("0")
        cash_to = Decimal("0")

    fd_interest = _round_k(rng, 20, 200, 10)
    stcg = _round_k(rng, 0, 250, 25) if rng.random() < 0.4 else Decimal("0")
    ltcg = _round_k(rng, 150, 450, 25) if rng.random() < 0.5 else Decimal("0")

    tds = _round_k(rng, 20, 150, 10)
    advance_tax = _round_k(rng, 10, 120, 10)
    tcs = _round_k(rng, 0, 30, 5) if difficulty == "hard" else Decimal("0")

    return MultiStepWordProblemInput(
        regime=regime,
        gross_salary=gross_salary,
        basic_plus_da=basic_plus_da,
        freelance_gross_receipts=freelance_gross,
        freelance_cash_receipts=freelance_cash,
        freelance_presumptive_44ada=True,
        business_digital_turnover=digital_to,
        business_cash_turnover=cash_to,
        business_presumptive_44ad=True,
        fd_interest=fd_interest,
        stcg_sec_196=stcg,
        ltcg_sec_198=ltcg,
        sec_123_80c_investments=_round_k(rng, 50, 150, 25) if regime == "old" else Decimal("0"),
        sec_126_80d_self_family=_round_k(rng, 15, 25, 5) if regime == "old" else Decimal("0"),
        tds_deducted=tds,
        advance_tax_paid=advance_tax,
        tcs_collected=tcs,
    )


def sample_profile(
    task_family: TaskFamily,
    rng: random.Random,
    difficulty: Difficulty = "standard",
) -> BaseModel:
    """Dispatch profile sampling for any of the 5 task families."""
    samplers = {
        "new_regime_income_tax": sample_new_regime_profile,
        "regime_comparison": sample_regime_comparison_profile,
        "rebate_marginal_relief": sample_rebate_marginal_relief_profile,
        "gst_invoice": sample_gst_invoice_profile,
        "multi_step_word_problem": sample_word_problem_profile,
    }
    if task_family not in samplers:
        raise ValueError(f"Unsupported task family: {task_family}")
    return samplers[task_family](rng, difficulty)
