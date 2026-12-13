"""PDF documents for a load, drawn with fpdf2 (no template files).

    providers:
      documents: [{provider: pdf}]

The load sheet (what a dispatcher needs on one page to book a truck) and the rate
confirmation sent to the booked carrier. BOLs and invoices follow with billing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, ClassVar

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from dispatch.adapters.storage.sheets_layout import EQUIPMENT_NAMES
from dispatch.domain import Load, Stop, StopType
from dispatch.domain.models import utcnow
from dispatch.ports.base import Capability, CapabilityNotSupportedError, Port
from dispatch.ports.documents import DocumentKind, RenderedDocument
from dispatch.registry import register

# The built-in PDF fonts cover Latin-1; map the usual typographic characters.
_REPLACE = str.maketrans({"—": "-", "–": "-", "→": "->", "‘": "'", "’": "'", "“": '"', "”": '"',
                          "…": "...", "•": "*", " ": " "})  # fmt: skip


def latin1(text: object) -> str:
    return str(text).translate(_REPLACE).encode("latin-1", "replace").decode("latin-1")


def _when(dt: datetime | None) -> str:
    if dt is None:
        return "-"
    zone = dt.strftime("%Z") or dt.strftime("%z")
    return f"{dt:%a %m/%d/%Y %H:%M} {zone}".strip()


def _money(value: object) -> str:
    return f"${value:,.2f}" if value is not None else "-"


class _Sheet(FPDF):
    def __init__(self, footer_text: str) -> None:
        super().__init__(format="Letter")
        self.footer_text = footer_text
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", size=7)
        self.set_text_color(120)
        self.cell(0, 5, latin1(self.footer_text), align="L")
        self.cell(0, 5, f"page {self.page_no()}", align="R")

    def heading(self, text: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 10)
        self.set_fill_color(235)
        self.cell(0, 6, latin1(text), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def fit(self, text: str, width: float) -> str:
        """Cut text that would run into the next column."""
        text = latin1(text)
        if self.get_string_width(text) <= width - 1:
            return text
        while text and self.get_string_width(text + "...") > width - 1:
            text = text[:-1]
        return text + "..."

    def pairs(self, items: list[tuple[str, str]], columns: int = 2) -> None:
        width = (self.w - self.l_margin - self.r_margin) / columns
        for i, (label, value) in enumerate(items):
            self.set_font("Helvetica", "B", 8)
            self.cell(width * 0.36, 5, self.fit(label, width * 0.36))
            self.set_font("Helvetica", size=9)
            last = i % columns == columns - 1 or i == len(items) - 1
            self.cell(
                width * 0.64, 5, self.fit(value or "-", width * 0.64),
                new_x=XPos.LMARGIN if last else XPos.RIGHT,
                new_y=YPos.NEXT if last else YPos.TOP,
            )  # fmt: skip


def render_load_sheet(load: Load, *, company: dict[str, Any] | None = None) -> bytes:
    company = company or {}
    footer = f"{load.id} v{load.version} - generated {utcnow():%Y-%m-%d %H:%M} UTC"
    pdf = _Sheet(footer)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 7, latin1(company.get("name") or ""), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=8)
    contact = " | ".join(
        latin1(x)
        for x in (company.get("contact"), company.get("email"), company.get("mc_number"))
        if x
    )
    pdf.cell(0, 4, contact, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "LOAD SHEET", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.heading(f"Shipment {load.refs.shipment_id or '-'}")
    equipment = EQUIPMENT_NAMES[load.equipment] if load.equipment else "-"
    if load.equipment and load.equipment_length_ft:
        equipment = f"{load.equipment_length_ft}' {equipment}"
    pdf.pairs(
        [
            ("Customer", load.customer_name or "-"),
            ("Status", load.status.value),
            ("Lane", load.lane()),
            ("Respond by", _when(load.response_required_by)),
            ("Equipment", equipment),
            ("Commodity", load.commodity or "-"),
            ("Weight", f"{load.weight_lbs:,} lbs" if load.weight_lbs is not None else "-"),
            ("Dispatcher", load.assigned_dispatcher or "-"),
            ("Rate", _money(load.rates.sell_rate or load.rates.linehaul)),
            ("Target buy", _money(load.rates.buy_rate)),
        ]
    )

    for stop in load.stops:
        _stop(pdf, stop)

    refs = [("PO", ", ".join(load.refs.po_numbers))] if load.refs.po_numbers else []
    refs += [
        (label, value)
        for label, value in (
            ("Payment ref", load.refs.pymt_ref),
            ("Trip #", load.refs.trip_number),
            ("Gate check-in", load.refs.gate_check_in),
        )
        if value
    ]
    refs += sorted(load.refs.extra.items())
    if refs:
        pdf.heading("References")
        pdf.pairs(refs)

    if load.notes or load.low_confidence_fields:
        pdf.heading("Notes")
        pdf.set_font("Helvetica", size=9)
        if load.notes:
            pdf.multi_cell(0, 4.5, latin1(load.notes), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if load.low_confidence_fields:
            pdf.set_text_color(170, 60, 0)
            check = "Check before booking: " + ", ".join(load.low_confidence_fields)
            pdf.multi_cell(0, 4.5, latin1(check), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(0)
    return bytes(pdf.output())


RATE_CON_TERMS = (
    "The carrier agrees to haul the load above for the rate stated, all in. Any change to "
    "the rate, the stops or the times is valid only when confirmed in writing by both sides.",
    "The carrier keeps its operating authority, cargo and liability insurance in force for "
    "the whole trip, does not re-broker the load and tells the broker of any delay at once.",
    "Payment follows the signed rate confirmation, the signed bill of lading and the proof "
    "of delivery.",
)


def _header(pdf: _Sheet, company: dict[str, Any], title: str) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 7, latin1(company.get("name") or ""), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=8)
    mc = f"MC {company['mc_number']}" if company.get("mc_number") else None
    contact = " | ".join(latin1(x) for x in (company.get("contact"), company.get("email"), mc) if x)
    pdf.cell(0, 4, contact, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def render_rate_con(load: Load, *, company: dict[str, Any] | None = None) -> bytes:
    """What the booked carrier signs: who hauls what, where, when, for how much. The
    customer's rate is not on it."""
    carrier = load.carrier
    if carrier is None:
        raise ValueError(f"load {load.id} has no booked carrier")
    company = company or {}
    offer = f" for offer {carrier.offer_id}" if carrier.offer_id else ""
    pdf = _Sheet(f"{load.id} - rate confirmation{offer} - "
                 f"generated {utcnow():%Y-%m-%d %H:%M} UTC")  # fmt: skip
    _header(pdf, company, "RATE CONFIRMATION")

    pdf.heading(f"Load {load.refs.shipment_id or load.id}")
    equipment = EQUIPMENT_NAMES[load.equipment] if load.equipment else "-"
    if load.equipment and load.equipment_length_ft:
        equipment = f"{load.equipment_length_ft}' {equipment}"
    pdf.pairs(
        [
            ("Booked", _when(carrier.booked_at)),
            ("Lane", load.lane()),
            ("Equipment", equipment),
            ("Commodity", load.commodity or "-"),
            ("Weight", f"{load.weight_lbs:,} lbs" if load.weight_lbs is not None else "-"),
            ("Dispatcher", load.assigned_dispatcher or "-"),
        ]
    )
    pdf.heading("Carrier")
    pdf.pairs(
        [
            ("Name", carrier.name),
            ("MC", carrier.mc_number or "-"),
            ("DOT", carrier.dot_number or "-"),
            ("Email", carrier.email or "-"),
            ("Phone", carrier.phone or "-"),
        ]
    )
    pdf.heading("Rate")
    pdf.set_font("Helvetica", "B", 12)
    rate = f"{_money(carrier.rate)} {load.rates.currency} all in"
    pdf.cell(0, 7, latin1(rate), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for stop in load.stops:
        _stop(pdf, stop)
    if load.refs.po_numbers:
        pdf.heading("References")
        pdf.pairs([("PO", ", ".join(load.refs.po_numbers))])
    pdf.heading("Terms")
    pdf.set_font("Helvetica", size=8)
    for term in RATE_CON_TERMS:
        pdf.multi_cell(0, 4, latin1(term), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)
    pdf.ln(6)
    width = (pdf.w - pdf.l_margin - pdf.r_margin) / 2
    pdf.set_font("Helvetica", size=9)
    for line in ("Broker: " + str(company.get("name") or ""), "Carrier: " + carrier.name):
        pdf.cell(width, 5, pdf.fit(line, width))
    pdf.ln(12)
    for _ in range(2):
        pdf.cell(width, 5, "Signature: ______________________")
    pdf.ln(7)
    for _ in range(2):
        pdf.cell(width, 5, "Name, date: _____________________")
    return bytes(pdf.output())


def _stop(pdf: _Sheet, stop: Stop) -> None:
    kind = "Pickup" if stop.type is StopType.PICKUP else "Delivery"
    facility, address = stop.facility, stop.facility.address
    pdf.heading(f"Stop {stop.seq}: {kind} - {address.short()}")
    window = _when(stop.appointment.start) if stop.appointment else "-"
    if stop.appointment and stop.appointment.end:
        window += f" to {stop.appointment.end:%H:%M}"
    street = ", ".join(x for x in (address.line1, address.line2) if x)
    pdf.pairs(
        [
            ("Facility", facility.name or "-"),
            ("Account", facility.account or "-"),
            ("Address", street or "-"),
            ("City", f"{address.short()} {address.postal_code or ''}".strip()),
            ("Appointment", window),
            ("Phone", facility.phone or "-"),
            ("Reference", stop.reference or "-"),
            ("Notes", stop.notes or "-"),
        ]
    )


@register(Port.DOCUMENTS, "pdf")
class PdfDocuments:
    provider: ClassVar[str] = "pdf"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.RENDER_DOCUMENT})

    def __init__(self, *, tenant_id: str, company: dict[str, Any] | None = None) -> None:
        self.tenant_id = tenant_id
        self.company = company

    async def render(self, kind: DocumentKind, load: Load) -> RenderedDocument:
        renderers = {"load_sheet": render_load_sheet, "rate_confirmation": render_rate_con}
        if kind not in renderers:
            raise CapabilityNotSupportedError(f"pdf documents: {kind} is not available yet")
        content = await asyncio.to_thread(renderers[kind], load, company=self.company)
        name = load.refs.shipment_id or load.id
        return RenderedDocument(
            kind=kind,
            filename=f"{kind}_{name}.pdf",
            mime_type="application/pdf",
            content=content,
        )
