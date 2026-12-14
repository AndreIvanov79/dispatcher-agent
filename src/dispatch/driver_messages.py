"""The driver's instructions for a load booked for a truck of ours (direction carrier).

The text is the code's, from the load as the broker's rate confirmation gave it: the
stops in order (facility, address, appointment in the stop's own time, reference), the
load's numbers, equipment, weight and the broker's notes. The rate only when the tenant
says so (`truck_dispatch.show_rate`). How it reaches the driver is DISPATCH_DRIVER_MESSAGES
in .env: `driver` (the bot sends it after an approval) or `dispatcher` (the dispatcher
forwards it and presses “Sent”).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from dispatch.domain import Load
from dispatch.domain.models import EQUIPMENT_LABELS, Stop, StopType
from dispatch.domain.timezones import tz_for_state

DRIVER_ACTION = "dispatch_driver"

# Kept on a load for our own use (a load booked by phone): not the driver's business.
OWN_REFS = frozenset({"board", "board_id", "broker_email", "broker_phone", "broker_mc",
                      "rate_con_of"})  # fmt: skip


def _when(stop: Stop) -> str | None:
    window = stop.appointment
    if window is None:
        return None
    zone = tz_for_state(stop.facility.address.state)

    def local(dt: datetime) -> datetime:
        """The clock the rate confirmation gave; the state's zone only names it (a state
        with two zones, like Texas around El Paso, must not move the appointment)."""
        named = dt.astimezone(zone) if zone else dt
        return named if named.utcoffset() == dt.utcoffset() else dt

    start = local(window.start)
    text = f"{start:%a %m/%d %H:%M}"
    if window.end is not None and window.end != window.start:
        end = local(window.end)
        text += f"–{end:%H:%M}" if end.date() == start.date() else f" – {end:%a %m/%d %H:%M}"
    return f"{text} {start:%Z}".rstrip()


def _stop(stop: Stop) -> list[str]:
    kind = "PICKUP" if stop.type is StopType.PICKUP else "DELIVERY"
    when = _when(stop)
    lines = [f"{stop.seq}. {kind}" + (f" · {when}" if when else "")]
    facility, address = stop.facility, stop.facility.address
    if facility.name:
        lines.append(facility.name)
    lines += [line for line in (address.line1, address.line2) if line]
    lines.append(" ".join(p for p in (address.short(), address.postal_code) if p))
    if facility.phone:
        lines.append(f"Phone: {facility.phone}")
    if stop.reference:
        lines.append(f"Ref: {stop.reference}")
    if stop.notes:
        lines.append(stop.notes)
    return lines


def _refs(load: Load) -> list[str]:
    refs = load.refs
    lines = []
    if refs.po_numbers:
        lines.append(f"PO: {', '.join(refs.po_numbers)}")
    for label, value in (("Trip", refs.trip_number), ("Gate check-in", refs.gate_check_in)):
        if value:
            lines.append(f"{label}: {value}")
    for key, value in refs.extra.items():
        if key not in OWN_REFS and value:
            lines.append(f"{key.replace('_', ' ').capitalize()}: {value}")
    return lines


def _goods(load: Load) -> str:
    length = f"{load.equipment_length_ft}' " if load.equipment_length_ft else ""
    facts = [f"{length}{EQUIPMENT_LABELS[load.equipment]}" if load.equipment else None,
             load.commodity,
             f"{load.weight_lbs:,} lbs" if load.weight_lbs is not None else None]  # fmt: skip
    return " · ".join(f for f in facts if f)


def driver_text(load: Load, *, show_rate: bool = False) -> str:
    """The instructions, in plain text (a chat message the driver reads on the road)."""
    name = load.refs.shipment_id or load.id
    unit = f" · truck {load.truck.unit_number}" if load.truck else ""
    lines = [f"Load {name}{unit}"]
    if load.customer_name:
        lines.append(f"Broker: {load.customer_name}")
    if goods := _goods(load):
        lines.append(goods)
    for stop in load.stops:
        lines += ["", *_stop(stop)]
    refs = _refs(load)
    notes = [n.strip() for n in (load.notes or "").splitlines() if n.strip()]
    if refs or notes:
        lines.append("")
    lines += refs
    if notes:
        lines += ["Notes:", *(f"- {n}" for n in notes)]
    pay = pay_of(load)
    if show_rate and pay is not None:
        lines += ["", f"Rate: ${pay:,.2f}"]
    return "\n".join(lines)


def pay_of(load: Load) -> Decimal | None:
    """What the load pays our truck (the booked rate)."""
    return load.carrier.rate if load.carrier is not None else load.rates.linehaul


def broker_email(load: Load) -> str | None:
    """Where the signed rate confirmation goes back to."""
    source = load.source
    if source is not None and source.channel == "email" and source.sender:
        return source.sender
    return load.refs.extra.get("broker_email") or None
