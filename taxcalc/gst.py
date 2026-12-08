"""GST 2.0 invoice calculator for Task Family 4 (FY 2026-27)."""

from __future__ import annotations

from decimal import Decimal

from taxcalc.engine import ZERO, StepRecorder, round_money
from taxcalc.loader import GstSlabRule, TaxRules, load_rules
from taxcalc.models import (
    GstInvoiceInput,
    GstInvoiceOutput,
    GstLineItemInput,
    GstLineItemOutput,
)


def _resolve_gst_slab(item: GstLineItemInput, rules: TaxRules) -> GstSlabRule:
    """Resolve and validate a line item's GST rate against FY 2026-27 GST 2.0 slabs."""
    if item.is_exempt:
        nil_slab = rules.get_gst_slab_by_id("nil")
        if nil_slab is None:
            raise ValueError("Nil GST slab missing from rules YAML.")
        return nil_slab

    if item.slab_id is not None:
        slab = rules.get_gst_slab_by_id(item.slab_id)
        if slab is None:
            raise ValueError(f"Unknown GST slab_id: {item.slab_id}")
        if item.gst_rate is not None and item.gst_rate != slab.total_rate:
            raise ValueError(
                f"Line item '{item.description}' specifies conflicting slab_id '{item.slab_id}' "
                f"({slab.total_rate}) and gst_rate ({item.gst_rate})."
            )
        return slab

    assert item.gst_rate is not None
    if item.gst_rate in rules.gst.phased_out_slabs:
        raise ValueError(
            f"GST rate {item.gst_rate} on '{item.description}' was phased out under GST 2.0 "
            "(56th GST Council Meeting, effective 2025-09-22). Valid slabs are: "
            f"{[str(s.total_rate) for s in rules.gst.rate_slabs]}."
        )

    slab = rules.get_gst_slab_by_rate(item.gst_rate)
    if slab is None:
        raise ValueError(
            f"Unsupported GST rate {item.gst_rate} on '{item.description}'. Valid FY 2026-27 slabs: "
            f"{[str(s.total_rate) for s in rules.gst.rate_slabs]}."
        )
    return slab


def calculate_gst_invoice(
    data: GstInvoiceInput,
    rules: TaxRules | None = None,
) -> GstInvoiceOutput:
    """Task Family 4: Compute multi-line GST invoice with CGST/SGST vs IGST split."""
    rules = rules or load_rules("2026-27")
    recorder = StepRecorder()

    is_intra = data.supplier_state.strip().casefold() == data.buyer_state.strip().casefold()
    supply_type = "intra_state" if is_intra else "inter_state"
    recorder.add(
        "determine_supply_type",
        "Compare supplier state and buyer state to determine CGST+SGST (intra-state) vs IGST (inter-state).",
        supply_type,
        inputs={"supplier_state": data.supplier_state, "buyer_state": data.buyer_state},
        citation="CGST Act, 2017 / IGST Act, 2017; Notifications 9/2025, 10/2025, 15/2025-CT(R)",
    )

    computed_items: list[GstLineItemOutput] = []
    total_taxable = ZERO
    total_cgst = ZERO
    total_sgst = ZERO
    total_igst = ZERO

    for idx, item in enumerate(data.line_items, start=1):
        slab = _resolve_gst_slab(item, rules)
        taxable_value = round_money((item.quantity * item.unit_price) - item.discount)

        if is_intra:
            cgst = round_money(taxable_value * slab.cgst_rate)
            sgst = round_money(taxable_value * slab.sgst_rate)
            igst = ZERO
        else:
            cgst = ZERO
            sgst = ZERO
            igst = round_money(taxable_value * slab.igst_rate)

        item_tax = round_money(cgst + sgst + igst)
        line_total = round_money(taxable_value + item_tax)

        total_taxable = round_money(total_taxable + taxable_value)
        total_cgst = round_money(total_cgst + cgst)
        total_sgst = round_money(total_sgst + sgst)
        total_igst = round_money(total_igst + igst)

        computed_items.append(
            GstLineItemOutput(
                description=item.description,
                hsn_sac=item.hsn_sac,
                quantity=item.quantity,
                unit_price=round_money(item.unit_price),
                discount=round_money(item.discount),
                taxable_value=taxable_value,
                slab_id=slab.id,
                gst_rate=slab.total_rate,
                cgst=cgst,
                sgst=sgst,
                igst=igst,
                total_tax=item_tax,
                line_total=line_total,
            )
        )
        recorder.add(
            f"line_item_{idx}",
            f"Compute taxable value and GST ({slab.label}) for '{item.description}'.",
            str(line_total),
            inputs={
                "taxable_value": str(taxable_value),
                "gst_rate": str(slab.total_rate),
                "cgst": str(cgst),
                "sgst": str(sgst),
                "igst": str(igst),
            },
            citation=", ".join(slab.citations) if slab.citations else None,
        )

    total_gst = round_money(total_cgst + total_sgst + total_igst)
    invoice_total = round_money(total_taxable + total_gst)
    recorder.add(
        "invoice_totals",
        "Sum taxable value and CGST/SGST/IGST across all line items to compute final invoice total.",
        str(invoice_total),
        formula="total_taxable_value + total_cgst + total_sgst + total_igst",
        inputs={
            "total_taxable_value": str(total_taxable),
            "total_cgst": str(total_cgst),
            "total_sgst": str(total_sgst),
            "total_igst": str(total_igst),
            "total_gst": str(total_gst),
        },
    )

    return GstInvoiceOutput(
        financial_year=rules.metadata.financial_year,
        steps=recorder.steps,
        supplier_state=data.supplier_state,
        buyer_state=data.buyer_state,
        supply_type=supply_type,
        line_items=computed_items,
        total_taxable_value=total_taxable,
        total_cgst=total_cgst,
        total_sgst=total_sgst,
        total_igst=total_igst,
        total_gst=total_gst,
        final_tax=total_gst,
        invoice_total=invoice_total,
    )
