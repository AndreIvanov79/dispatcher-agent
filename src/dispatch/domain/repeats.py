"""A shipment that comes again in a new email: the same load, not a second one.

Shippers resend tenders: a reminder, a revised pickup time, the same email forwarded.
The repeat is matched to the stored load by shipment id and customer. While the tender
is unanswered the load takes the new values; once it was answered the load keeps what
was agreed and people hear only of real conflicts: a value the load had and the new email
contradicts. What the email merely adds (a company the first one did not name) and the
free-text notes, which no two readings of an email word alike, are not conflicts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from dispatch.domain.models import Direction, Load, LoadRefs, Rates, Stop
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
)
RATE_FIELDS = ("linehaul", "fuel_surcharge", "sell_rate", "accessorials")


@dataclass(frozen=True)
class Difference:
    texts: list[str]  # in words, e.g. "pickup Mon 03/31 07:00 → Tue 04/01 07:00"
    conflict: bool  # the load had another value; False: the email only adds one


@dataclass(frozen=True)
class Repeat:
    load: Load  # the stored load, updated when `updated`
    changes: list[str] = field(default_factory=list)  # what people are told, in words
    updated: bool = False  # whether the load took the new values


def _company(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").casefold())


def same_shipment(stored: Load, new: Load) -> bool:
    """Same direction and shipment id, and the same customer when both emails name one.
    (A shipper's tender and a broker's rate confirmation never merge, even with equal
    numbers.)"""
    if stored.direction is not new.direction:
        return False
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
    found: list[Difference] = []
    for name in FIELDS:
        value, old = getattr(new, name), getattr(stored, name)
        if _empty(value) or value == old:
            continue
        if name == "stops" and _same_stops(stored.stops, value):
            continue
        update[name] = value
        found.append(Difference(_describe(name, stored, new), conflict=not _empty(old)))

    refs = _merge_refs(stored.refs, new.refs, found)
    if refs != stored.refs:
        update["refs"] = refs
    pay: list[Difference] = []
    rates = _merge_rates(stored.rates, new.rates, pay)
    if stored.direction is Direction.CARRIER and not can_change(stored):
        return _revised_rate_con(stored, new, update, found, pay)
    found += pay
    if rates != stored.rates:
        update["rates"] = rates

    if not can_change(stored):  # answered: the load stays, only conflicts are news
        return Repeat(stored, [t for d in found if d.conflict for t in d.texts])
    changes = [t for d in found for t in d.texts]
    if not update:
        return Repeat(stored, changes)
    update["low_confidence_fields"] = new.low_confidence_fields
    return Repeat(stored.model_copy(update=update), changes, updated=True)


def _revised_rate_con(
    stored: Load, new: Load, update: dict[str, Any], found: list[Difference],
    pay: list[Difference],
) -> Repeat:  # fmt: skip
    """A broker's revised rate confirmation for a load our truck hauls: its stops and
    numbers are taken even once booked (the driver goes by them); a different pay is
    only told: the agreed one stays until people settle it."""
    changes = [t for d in found for t in d.texts]
    changes += [f"{t} (not changed: settle it with the broker)"
                for d in pay if d.conflict for t in d.texts]  # fmt: skip
    if not update or stored.status is LoadStatus.CANCELLED:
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
    label = name.replace("_", " ").replace(" ft", "")
    return [f"{label} {getattr(old, name) or 'none'} → {getattr(new, name)}"]


def _merge_refs(old: LoadRefs, new: LoadRefs, found: list[Difference]) -> LoadRefs:
    update: dict[str, Any] = {}
    po = [p for p in new.po_numbers if p not in old.po_numbers]
    if po:  # another PO number adds to the list, it contradicts nothing
        update["po_numbers"] = [*old.po_numbers, *po]
        found.append(Difference(["PO " + ", ".join(po)], conflict=False))
    for name in ("pymt_ref", "trip_number", "gate_check_in"):
        value, before = getattr(new, name), getattr(old, name)
        if value and value != before:
            update[name] = value
            text = f"{name.replace('_', ' ')} {before or 'none'} → {value}"
            found.append(Difference([text], conflict=bool(before)))
    extra = {k: v for k, v in new.extra.items() if v and old.extra.get(k) != v}
    if extra:
        update["extra"] = {**old.extra, **extra}
        for key, value in extra.items():
            found.append(Difference([f"{key} {old.extra.get(key) or 'none'} → {value}"],
                                    conflict=bool(old.extra.get(key))))  # fmt: skip
    return old.model_copy(update=update) if update else old


def _merge_rates(old: Rates, new: Rates, found: list[Difference]) -> Rates:
    update: dict[str, Any] = {}
    for name in RATE_FIELDS:
        value, before = getattr(new, name), getattr(old, name)
        if _empty(value) or value == before:
            continue
        update[name] = value
        if name == "accessorials":
            text = "accessorials"
        else:
            label = name.replace("_", " ").replace("sell rate", "rate")
            text = f"{label} {_money(before)} → {_money(value)}"
        found.append(Difference([text], conflict=not _empty(before)))
    return old.model_copy(update=update) if update else old
