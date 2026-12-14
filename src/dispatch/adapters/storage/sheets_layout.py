"""How a load becomes a spreadsheet row: columns, value functions and presets.

Pure functions, no I/O, shared by every table backend (Google Sheets now; Excel,
Airtable and the like later).

A layout is the visible columns people work with, plus system columns the adapter
needs to use the sheet as a database:

    load_id      key for upserts
    version      optimistic locking
    updated_at   last write
    data         the full load as JSON: the visible columns are a view of it

Columns are matched by header text, so people may reorder them or add their own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field

from dispatch.domain import EquipmentType, Load, Stop

SYSTEM_COLUMNS = ("load_id", "version", "updated_at", "data")

EQUIPMENT_NAMES = {
    EquipmentType.VAN: "DRY",
    EquipmentType.REEFER: "REEFER",
    EquipmentType.FLATBED: "FLATBED",
    EquipmentType.STEP_DECK: "STEP DECK",
    EquipmentType.POWER_ONLY: "POWER ONLY",
    EquipmentType.OTHER: "OTHER",
}


def to_12h(dt: datetime) -> str:
    """07:00 → 7AM, 13:30 → 1:30PM (the format dispatchers used in the old sheet)."""
    suffix = "AM" if dt.hour < 12 else "PM"
    hour = dt.hour % 12 or 12
    return f"{hour}{suffix}" if dt.minute == 0 else f"{hour}:{dt.minute:02d}{suffix}"


def _start(stop: Stop | None) -> datetime | None:
    return stop.appointment.start if stop and stop.appointment else None


def _date(stop: Stop | None) -> str:
    start = _start(stop)
    return start.strftime("%m/%d/%Y") if start else ""


def _time(stop: Stop | None) -> str:
    start = _start(stop)
    return start.strftime("%H:%M") if start else ""


def _city_state(stop: Stop | None) -> str:
    return stop.facility.address.short() if stop else ""


def _with_time(stop: Stop | None) -> str:
    start = _start(stop)
    return f"{_city_state(stop)} {to_12h(start)}".strip() if start else _city_state(stop)


def _with_date_time(stop: Stop | None) -> str:
    start = _start(stop)
    if not start:
        return _city_state(stop)
    return f"{_city_state(stop)} {start.month}/{start.day} {to_12h(start)}".strip()


def _money(value: object) -> str:
    return f"{value:.2f}" if value is not None else ""


def _carrier(ld: Load) -> str:
    """Who hauls it, once booked: the carrier ("Name (MC …, DOT …)"), and for a load one of
    our trucks hauls (direction carrier) the truck as well."""
    who = ld.carrier.label() if ld.carrier else ""
    if ld.truck is None:
        return who
    truck = f"truck {ld.truck.unit_number}"
    return f"{who}, {truck}" if who else truck


ValueFn = Callable[[Load], str]


def _stop_values(prefix: str, pick: Callable[[Load], Stop | None]) -> dict[str, ValueFn]:
    def field(get: Callable[[Stop], str | None]) -> ValueFn:
        return lambda ld: (get(s) or "") if (s := pick(ld)) else ""

    return {
        f"{prefix}_account": field(lambda s: s.facility.account),
        f"{prefix}_location_name": field(lambda s: s.facility.name),
        f"{prefix}_address": field(lambda s: s.facility.address.line1),
        f"{prefix}_city_state": lambda ld: _city_state(pick(ld)),
        f"{prefix}_zip": field(lambda s: s.facility.address.postal_code),
        f"{prefix}_phone": field(lambda s: s.facility.phone),
    }


def _origin(ld: Load) -> Stop | None:
    return ld.origin


def _destination(ld: Load) -> Stop | None:
    return ld.destination


# Values a column can show. Custom layouts pick from these by name.
VALUES: dict[str, ValueFn] = {
    "shipment_id": lambda ld: ld.refs.shipment_id or "",
    "status": lambda ld: ld.status.value,
    "customer": lambda ld: ld.customer_name or "",
    "carrier": _carrier,
    "truck": lambda ld: ld.truck.unit_number if ld.truck else "",
    "assigned_dispatcher": lambda ld: ld.assigned_dispatcher or "",
    "response_required_by": lambda ld: (
        ld.response_required_by.strftime("%m/%d/%Y %H:%M:%S") if ld.response_required_by else ""
    ),
    "rate": lambda ld: _money(ld.rates.sell_rate or ld.rates.linehaul),
    "buy_rate": lambda ld: _money(ld.rates.buy_rate),
    "equipment": lambda ld: EQUIPMENT_NAMES[ld.equipment] if ld.equipment else "",
    "commodity": lambda ld: ld.commodity or "",
    "weight": lambda ld: str(ld.weight_lbs) if ld.weight_lbs is not None else "",
    "pickup_date": lambda ld: _date(ld.origin),
    "pickup_time": lambda ld: _time(ld.origin),
    "delivery_date": lambda ld: _date(ld.destination),
    "delivery_time": lambda ld: _time(ld.destination),
    "origin_with_time": lambda ld: _with_time(ld.origin),
    "destination_with_date_time": lambda ld: _with_date_time(ld.destination),
    "blank": lambda ld: "",
    **_stop_values("origin", _origin),
    **_stop_values("dest", _destination),
}


class ColumnSpec(BaseModel):
    header: str
    value: str = Field(description="A key of VALUES")


@dataclass(frozen=True)
class Layout:
    columns: tuple[ColumnSpec, ...]

    def __post_init__(self) -> None:
        unknown = [c.value for c in self.columns if c.value not in VALUES]
        if unknown:
            raise ValueError(f"unknown column values {unknown}; available: {sorted(VALUES)}")
        headers = [c.header for c in self.columns] + list(SYSTEM_COLUMNS)
        if len(set(headers)) != len(headers):
            raise ValueError(f"duplicate column headers in {headers}")

    @property
    def headers(self) -> list[str]:
        return [c.header for c in self.columns] + list(SYSTEM_COLUMNS)

    def values(self, load: Load) -> dict[str, str]:
        row = {c.header: VALUES[c.value](load) for c in self.columns}
        row |= {
            "load_id": load.id,
            "version": str(load.version),
            "updated_at": load.updated_at.isoformat(),
            "data": load.model_dump_json(),
        }
        return row


def _cols(*pairs: tuple[str, str]) -> tuple[ColumnSpec, ...]:
    return tuple(ColumnSpec(header=h, value=v) for h, v in pairs)


PRESETS: dict[str, Layout] = {
    # The dispatcher board of the old project (A..G).
    "dispatcher_board": Layout(
        _cols(
            ("Pickup Date", "pickup_date"),
            ("Equipment", "equipment"),
            ("Origin", "origin_with_time"),
            ("Destination", "destination_with_date_time"),
            ("Drop Off Hours", "blank"),
            ("Shipment ID", "shipment_id"),
            ("Weight", "weight"),
        )
    ),
    # Every tender field, in the old project's order.
    "tender_full": Layout(
        _cols(
            ("Shipment ID", "shipment_id"),
            ("Carrier", "carrier"),
            ("Response Required By", "response_required_by"),
            ("Rate", "rate"),
            ("Equipment", "equipment"),
            ("Commodity", "commodity"),
            ("Pickup Date", "pickup_date"),
            ("Pickup Time", "pickup_time"),
            ("Delivery Date", "delivery_date"),
            ("Delivery Time", "delivery_time"),
            ("Origin Account", "origin_account"),
            ("Origin Location", "origin_location_name"),
            ("Origin Address", "origin_address"),
            ("Origin City/State", "origin_city_state"),
            ("Origin ZIP", "origin_zip"),
            ("Origin Phone", "origin_phone"),
            ("Dest Account", "dest_account"),
            ("Dest Location", "dest_location_name"),
            ("Dest Address", "dest_address"),
            ("Dest City/State", "dest_city_state"),
            ("Dest ZIP", "dest_zip"),
            ("Dest Phone", "dest_phone"),
            ("Status", "status"),
            ("Dispatcher", "assigned_dispatcher"),
        )
    ),
}


def layout_from(preset: str | None, columns: list[dict[str, str]] | None) -> Layout:
    if columns:
        return Layout(tuple(ColumnSpec.model_validate(c) for c in columns))
    name = preset or "tender_full"
    if name not in PRESETS:
        raise ValueError(f"unknown sheet layout {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]
