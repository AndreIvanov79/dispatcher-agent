"""A shipment that comes again in a new email: the same load, not a second one.

Shippers resend tenders: a reminder, a revised pickup time, the same email forwarded.
The repeat is matched to the stored load by shipment id and customer. While the tender
is unanswered the load takes the new values; once it was answered the load keeps what
was agreed and people are told how the new email differs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from dispatch.domain.models import Load, LoadRefs, Rates, Stop
from dispatch.domain.status import LoadStatus

# Before the shipper has an answer the load may still change with their emails.
UNANSWERED = frozenset({LoadStatus.NEW, LoadStatus.PARSED, LoadStatus.PRICED})
# Taken from the new email when it has a value (an empty field keeps the stored one).
FIELDS = (
    "customer_name",
    "equipment",
    "equipment_length_ft",
    "commodity",
    "weight_lbs",
    "stops",
    "response_required_by",
    "notes",
)
RATE_FIELDS = ("linehaul", "fuel_surcharge", "sell_rate", "accessorials")


@dataclass(frozen=True)
class Repeat:
    load: Load  # the stored load, updated when `updated`
    changes: list[str] = field(default_factory=list)  # how the new email differs, in words
    updated: bool = False  # whether the load took the new values


def _company(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").casefold())


def same_shipment(stored: Load, new: Load) -> bool:
    """Same shipment id, and the same customer when both emails name one."""
    if not new.refs.shipment_id or stored.refs.shipment_id != new.refs.shipment_id:
        return False
    if stored.status is LoadStatus.CANCELLED:
        return False  # a closed load: a new tender starts a new one
    a, b = _company(stored.customer_name), _company(new.customer_name)
    return not a or not b or a == b


def can_change(load: Load) -> bool:
    status = load.hold_from if load.status is LoadStatus.ON_HOLD else load.status
    return status in UNANSWERED


def merge_repeat(stored: Load, new: Load) -> Repeat:
    """What the new email changes, and the load with those changes when it may change."""
    update: dict[str, Any] = {}
    changes: list[str] = []
    for name in FIELDS:
        value = getattr(new, name)
        if _empty(value) or value == getattr(stored, name):
            continue
        if name == "stops" and _same_stops(stored.stops, value):
            continue
        update[name] = value
        changes.extend(_describe(name, stored, new))

    refs = _merge_refs(stored.refs, new.refs, changes)
    if refs != stored.refs:
        update["refs"] = refs
    rates = _merge_rates(stored.rates, new.rates, changes)
    if rates != stored.rates:
        update["rates"] = rates

    if not update or not can_change(stored):
        return Repeat(stored, changes)
    update["low_confidence_fields"] = new.low_confidence_fields
    return Repeat(stored.model_copy(update=update), changes, updated=True)


# --- helpers -------------------------------------------------------------------------


def _empty(value: object) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _stop_key(stop: Stop) -> tuple[object, ...]:
    a = stop.facility.address
    when = stop.appointment
    return (stop.type, a.city, a.state, a.postal_code, a.line1,
            when.start if when else None, when.end if when else None)  # fmt: skip


def _same_stops(old: list[Stop], new: list[Stop]) -> bool:
    return [_stop_key(s) for s in old] == [_stop_key(s) for s in new]


def _when(stop: Stop | None) -> datetime | None:
    return stop.appointment.start if stop and stop.appointment else None


def _date(dt: datetime | None) -> str:
    return f"{dt:%a %m/%d %H:%M}" if dt else "none"


def _money(value: Decimal | None) -> str:
    return f"${value:,.2f}" if value is not None else "none"


def _describe(name: str, old: Load, new: Load) -> list[str]:
    if name == "stops":
        found = []
        if old.lane() != new.lane():
            found.append(f"lane {old.lane()} → {new.lane()}")
        for label, a, b in (("pickup", old.origin, new.origin),
                            ("delivery", old.destination, new.destination)):  # fmt: skip
            if _when(a) != _when(b):
                found.append(f"{label} {_date(_when(a))} → {_date(_when(b))}")
        return found or ["stop details"]
    if name == "weight_lbs":
        return [f"weight {old.weight_lbs or 0:,} → {new.weight_lbs or 0:,} lbs"]
    if name == "response_required_by":
        return [f"respond by {_date(old.response_required_by)} → {_date(new.response_required_by)}"]
    if name == "notes":
        return ["notes"]
    label = name.replace("_", " ").replace(" ft", "")
    return [f"{label} {getattr(old, name) or 'none'} → {getattr(new, name)}"]


def _merge_refs(old: LoadRefs, new: LoadRefs, changes: list[str]) -> LoadRefs:
    update: dict[str, Any] = {}
    po = [p for p in new.po_numbers if p not in old.po_numbers]
    if po:
        update["po_numbers"] = [*old.po_numbers, *po]
        changes.append("PO " + ", ".join(po))
    for name in ("pymt_ref", "trip_number", "gate_check_in"):
        value = getattr(new, name)
        if value and value != getattr(old, name):
            update[name] = value
            changes.append(f"{name.replace('_', ' ')} {getattr(old, name) or 'none'} → {value}")
    extra = {k: v for k, v in new.extra.items() if v and old.extra.get(k) != v}
    if extra:
        update["extra"] = {**old.extra, **extra}
        changes.append(", ".join(extra))
    return old.model_copy(update=update) if update else old


def _merge_rates(old: Rates, new: Rates, changes: list[str]) -> Rates:
    update: dict[str, Any] = {}
    for name in RATE_FIELDS:
        value = getattr(new, name)
        if _empty(value) or value == getattr(old, name):
            continue
        update[name] = value
        if name == "accessorials":
            changes.append("accessorials")
        else:
            label = name.replace("_", " ").replace("sell rate", "rate")
            changes.append(f"{label} {_money(getattr(old, name))} → {_money(value)}")
    return old.model_copy(update=update) if update else old
