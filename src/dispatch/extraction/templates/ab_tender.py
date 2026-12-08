"""Email load tenders with asterisk-wrapped fields.

This is the format of a large shipper's tendering system seen in the legacy
prototype (`dispatcher_project/partial/parser.py`), rewritten to produce
`ExtractedLoad`, to handle any number of stops and to keep timezone labels
("EASTERN TIME") instead of dropping them.
"""

from __future__ import annotations

import re
from datetime import datetime

from dispatch.domain.timezones import tz_from_label
from dispatch.extraction.schema import ExtractedLoad, ExtractedReference, ExtractedStop

NAME = "ab_tender"

_STOP_HEADER = re.compile(r"\*Stop Number\*\s*\*Stop Type\*\s*\*Commodity\*\s*\*Gate Check-In #\*")
_STOP_ROW = re.compile(r"\*(\d+)\*\s*\*(PICKUP|DELIVERY)\*\s*\*([^*]+)\*\s*\*([^*]+)\*")
_TRIP_ROW = re.compile(
    r"\*Trip Number\*.*?\*Non-Alcohol\*\s*"
    r"\*(\d+)\*\s*\*(\d+)\*\s*\*([^*]+)\*\s*\*([^*]+)\*\s*\*([^*]+)\*",
    re.DOTALL,
)
_DATETIME = re.compile(r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2})(?::\d{2})?")
_EQUIPMENT = {"DRY": "V", "VAN": "V", "REEFER": "R", "REFRIGERATED": "R", "FLATBED": "F"}


def matches(text: str) -> bool:
    return "LOAD TENDER*" in text.upper() and bool(_STOP_HEADER.search(text))


def _field(label: str, block: str) -> str | None:
    m = re.search(rf"\*{re.escape(label)}:\*\s*(.+)", block)
    return m.group(1).strip() if m else None


def _iso_local(date_str: str, time_str: str) -> str:
    return datetime.strptime(f"{date_str} {time_str}", "%m/%d/%Y %H:%M").strftime("%Y-%m-%dT%H:%M")


def _tz_name(label: str | None) -> str | None:
    tz = tz_from_label(label)
    return tz.key if tz else None


def _customer(text: str) -> str | None:
    head = text.split("*ORIGINAL LOAD TENDER*")[0]
    senders = re.findall(r"^From:\s*(.+?)\s*<", head, re.MULTILINE)
    return senders[-1].strip() if senders else None


def _instructions(text: str) -> list[str]:
    m = re.search(r"\*Tender Instructions:\*(.*?)\*Stop Number\*", text, re.DOTALL)
    if not m:
        return []
    items: list[str] = []
    current: list[str] = []
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if line.startswith("- "):
            if current:
                items.append(" ".join(current))
            current = [line[2:].strip()]
        elif line and current:
            current.append(line)
    if current:
        items.append(" ".join(current))
    return [re.sub(r"\s+\.$", ".", item) for item in items]


def _stop(block: str, sequence: int, kind: str) -> ExtractedStop:
    city_state = re.search(r"\*([A-Z][A-Z .'-]*?)\s*,\s*([A-Z]{2})\*\s+(\d{5})", block)
    phone = re.search(r"\*Phone:\*\s*(\d+)", block)
    when = re.search(
        r"\*(?:PULL DATE/TIME|DELIVERY DATE)\*\s*\*" + _DATETIME.pattern + r"\s*([A-Z ]*TIME)?",
        block,
    )
    return ExtractedStop(
        sequence=sequence,
        type="pickup" if kind == "PICKUP" else "delivery",
        facility_account=_field("Account #", block),
        facility_name=_field("Location Name", block),
        address_line=_field("Address", block),
        city=city_state.group(1).strip() if city_state else "",
        state=city_state.group(2) if city_state else "",
        postal_code=city_state.group(3) if city_state else None,
        phone=phone.group(1) if phone else None,
        appointment_local=_iso_local(when.group(1), when.group(2)) if when else None,
        timezone=_tz_name(when.group(3)) if when else None,
    )


def parse(text: str) -> ExtractedLoad:
    response = re.search(
        r"\*Response Time Required By:\*\*" + _DATETIME.pattern + r"\*\s*([A-Z ]*TIME)?", text
    )
    rate = re.search(r"Linehaul Rate is\s*\$([\d,]+(?:\.\d+)?)", text)

    headers = [m.start() for m in _STOP_HEADER.finditer(text)]
    blocks = [
        text[start:end] for start, end in zip(headers, [*headers[1:], len(text)], strict=True)
    ]
    stops, commodity, gate = [], None, None
    for block in blocks:
        row = _STOP_ROW.search(block)
        if not row:
            continue
        commodity = commodity or row.group(3).strip()
        gate = gate or row.group(4).strip()
        stops.append(_stop(block, int(row.group(1)), row.group(2)))

    references: list[ExtractedReference] = []
    shipment_id, equipment_raw = gate, commodity
    trip = _TRIP_ROW.search(text)
    if trip:
        references.append(ExtractedReference(name="trip_number", value=trip.group(1)))
        shipment_id = trip.group(3).strip()
        references.append(ExtractedReference(name="pymt_ref", value=trip.group(4).strip()))
        equipment_raw = trip.group(5).strip()
    if gate:
        references.append(ExtractedReference(name="gate_check_in", value=gate))

    low: list[str] = []
    equipment = _EQUIPMENT.get((equipment_raw or "").upper())
    if equipment_raw and equipment is None:
        low.append("equipment")

    return ExtractedLoad(
        document_type="load_tender",
        customer_name=_customer(text),
        shipment_id=shipment_id,
        references=references,
        equipment=equipment,
        commodity=commodity,
        weight_lbs=None,
        linehaul_rate_usd=float(rate.group(1).replace(",", "")) if rate else None,
        response_required_by_local=(
            _iso_local(response.group(1), response.group(2)) if response else None
        ),
        response_timezone=_tz_name(response.group(3)) if response else None,
        stops=stops,
        special_instructions=_instructions(text),
        low_confidence_fields=low,
    )
