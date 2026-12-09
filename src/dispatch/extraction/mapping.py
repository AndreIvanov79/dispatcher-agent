"""Deterministic mapping ExtractedLoad → domain Load."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from dispatch.domain import (
    Address,
    Direction,
    EquipmentType,
    Facility,
    Load,
    LoadRefs,
    Rates,
    SourceRef,
    Stop,
    StopType,
    TimeWindow,
)
from dispatch.domain.timezones import localize, tz_for_state, tz_from_name
from dispatch.extraction.schema import ExtractedLoad, ExtractedStop

_KNOWN_REFS = {"pymt_ref", "trip_number", "gate_check_in"}

# "Call your Example Brewing Transportation Coordinator": models copy the role along
# with the company. The customer is the company, so a trailing role is dropped: a
# person's role with its qualifiers ("Transportation Coordinator"), or a group word
# alone ("Logistics Team" keeps "Logistics", often part of the company's name).
_PERSON_ROLE = re.compile(
    r"(?:\s+(?:transportation|transport|shipping|traffic|customer|account|load|tender|"
    r"planning|service))*"
    r"\s+(?:coordinators?|managers?|planners?|dispatchers?|representatives?|reps?|"
    r"analysts?|specialists?)\s*$",
    re.IGNORECASE,
)
_GROUP = re.compile(r"\s+(?:team|department|dept\.?|desk|office)\s*$", re.IGNORECASE)


def company_name(name: str | None) -> str | None:
    """The company in a customer name, without a trailing role: 'Example Brewing
    Transportation Coordinator' → 'Example Brewing'."""
    if not name:
        return name
    cleaned = _GROUP.sub("", _PERSON_ROLE.sub("", name.strip())).strip(" ,-–—")
    return cleaned or name.strip()


def _parse_local(value: str) -> datetime:
    return datetime.fromisoformat(value.strip().replace(" ", "T"))


def _resolve_tz(name: str | None, state: str | None, field: str, low: list[str]) -> ZoneInfo:
    tz = tz_from_name(name)
    if tz is None:
        tz = tz_for_state(state) or ZoneInfo("America/Chicago")
        low.append(field)
    return tz


def _stop(i: int, seq: int, s: ExtractedStop, low: list[str]) -> Stop:
    appointment = None
    if s.appointment_local:
        tz = _resolve_tz(s.timezone, s.state, f"stops[{i}].timezone", low)
        appointment = TimeWindow(start=localize(_parse_local(s.appointment_local), tz))
    return Stop(
        seq=seq,
        type=StopType(s.type),
        facility=Facility(
            account=s.facility_account,
            name=s.facility_name,
            address=Address(
                line1=s.address_line, city=s.city, state=s.state, postal_code=s.postal_code
            ),
            phone=s.phone,
        ),
        appointment=appointment,
    )


def to_load(
    extracted: ExtractedLoad,
    *,
    tenant_id: str,
    source: SourceRef | None = None,
    direction: Direction | None = None,
) -> Load:
    low = list(extracted.low_confidence_fields)
    # Models number stops from 0 or 1, sometimes with gaps or repeats: keep their order
    # (list order breaks ties) and renumber 1..N.
    ordered = sorted(enumerate(extracted.stops), key=lambda p: (p[1].sequence, p[0]))
    stops = [_stop(i, n, s, low) for n, (i, s) in enumerate(ordered, start=1)]

    refs = LoadRefs(shipment_id=extracted.shipment_id)
    for ref in extracted.references:
        key = ref.name.strip().lower().replace(" ", "_").rstrip(".#_")
        if key in _KNOWN_REFS:
            setattr(refs, key, ref.value)
        elif key in {"po", "po_number"}:
            refs.po_numbers.append(ref.value)
        else:
            refs.extra[key] = ref.value

    response_by = None
    if extracted.response_required_by_local:
        origin_state = next((s.state for s in extracted.stops if s.type == "pickup"), None)
        tz = _resolve_tz(extracted.response_timezone, origin_state, "response_timezone", low)
        response_by = localize(_parse_local(extracted.response_required_by_local), tz)

    linehaul = (
        Decimal(str(extracted.linehaul_rate_usd))
        if extracted.linehaul_rate_usd is not None
        else None
    )
    if direction is None:
        direction = (
            Direction.BROKERED if extracted.document_type == "load_tender" else Direction.CARRIER
        )
    return Load(
        tenant_id=tenant_id,
        direction=direction,
        customer_name=company_name(extracted.customer_name),
        refs=refs,
        equipment=EquipmentType(extracted.equipment) if extracted.equipment else None,
        commodity=extracted.commodity,
        weight_lbs=extracted.weight_lbs,
        stops=stops,
        rates=Rates(
            linehaul=linehaul,
            sell_rate=linehaul if direction is Direction.BROKERED else None,
        ),
        response_required_by=response_by,
        source=source,
        low_confidence_fields=sorted(set(low)),
        notes="\n".join(extracted.special_instructions) or None,
    )
