"""Tests for Family 4: GST 2.0 multi-line invoices."""

from __future__ import annotations

from decimal import Decimal

import pytest

from taxcalc import GstInvoiceInput, GstLineItemInput, calculate_gst_invoice


def test_gst_intra_state_multi_line_with_exempt_merit_and_standard() -> None:
    res = calculate_gst_invoice(
        GstInvoiceInput(
            supplier_state="Karnataka",
            buyer_state="  karnataka ",
            line_items=[
                GstLineItemInput(
                    description="Individual Health Insurance",
                    unit_price=Decimal("25000"),
                    is_exempt=True,
                ),
                GstLineItemInput(
                    description="Toilet Soaps",
                    quantity=Decimal("10"),
                    unit_price=Decimal("200"),
                    gst_rate=Decimal("0.05"),
                ),
                GstLineItemInput(
                    description="Split AC",
                    unit_price=Decimal("40000"),
                    slab_id="standard",
                ),
            ],
        )
    )
    assert res.supply_type == "intra_state"
    assert res.total_taxable_value == Decimal("67000.00")
    assert res.total_cgst == Decimal("3650.00")
    assert res.total_sgst == Decimal("3650.00")
    assert res.total_igst == Decimal("0.00")
    assert res.total_gst == Decimal("7300.00")
    assert res.final_tax == Decimal("7300.00")
    assert res.invoice_total == Decimal("74300.00")


def test_gst_inter_state_niche_and_demerit_slabs() -> None:
    res = calculate_gst_invoice(
        GstInvoiceInput(
            supplier_state="Maharashtra",
            buyer_state="Tamil Nadu",
            line_items=[
                GstLineItemInput(
                    description="Rough Diamonds",
                    unit_price=Decimal("200000"),
                    slab_id="special_diamonds",
                ),
                GstLineItemInput(
                    description="Gold Ornament",
                    unit_price=Decimal("100000"),
                    gst_rate=Decimal("0.03"),
                ),
                GstLineItemInput(
                    description="Aerated Beverages",
                    unit_price=Decimal("10000"),
                    slab_id="demerit",
                ),
            ],
        )
    )
    assert res.supply_type == "inter_state"
    assert res.total_cgst == Decimal("0.00")
    assert res.total_sgst == Decimal("0.00")
    # 500 + 3000 + 4000 = 7500
    assert res.total_igst == Decimal("7500.00")
    assert res.invoice_total == Decimal("317500.00")


def test_gst_quantity_and_discount_computation() -> None:
    res = calculate_gst_invoice(
        GstInvoiceInput(
            supplier_state="Gujarat",
            buyer_state="Gujarat",
            line_items=[
                GstLineItemInput(
                    description="Cement Bags",
                    quantity=Decimal("20"),
                    unit_price=Decimal("400"),
                    discount=Decimal("500"),
                    gst_rate=Decimal("0.18"),
                )
            ],
        )
    )
    # Taxable = 8000 - 500 = 7500; 18% = 1350 (675 CGST + 675 SGST)
    assert res.total_taxable_value == Decimal("7500.00")
    assert res.total_cgst == Decimal("675.00")
    assert res.total_sgst == Decimal("675.00")
    assert res.invoice_total == Decimal("8850.00")


def test_gst_rejects_phased_out_12_and_28_percent_slabs() -> None:
    for old_rate in (Decimal("0.12"), Decimal("0.28")):
        with pytest.raises(ValueError, match="phased out under GST 2.0"):
            calculate_gst_invoice(
                GstInvoiceInput(
                    supplier_state="Delhi",
                    buyer_state="Delhi",
                    line_items=[
                        GstLineItemInput(
                            description="Legacy item",
                            unit_price=Decimal("1000"),
                            gst_rate=old_rate,
                        )
                    ],
                )
            )


def test_gst_rejects_unsupported_rate_and_conflicting_slab_id() -> None:
    with pytest.raises(ValueError, match="Unsupported GST rate"):
        calculate_gst_invoice(
            GstInvoiceInput(
                supplier_state="Delhi",
                buyer_state="Delhi",
                line_items=[
                    GstLineItemInput(
                        description="Invalid rate item",
                        unit_price=Decimal("1000"),
                        gst_rate=Decimal("0.15"),
                    )
                ],
            )
        )

    with pytest.raises(ValueError, match="conflicting slab_id"):
        calculate_gst_invoice(
            GstInvoiceInput(
                supplier_state="Delhi",
                buyer_state="Delhi",
                line_items=[
                    GstLineItemInput(
                        description="Conflicting item",
                        unit_price=Decimal("1000"),
                        slab_id="merit",
                        gst_rate=Decimal("0.18"),
                    )
                ],
            )
        )
