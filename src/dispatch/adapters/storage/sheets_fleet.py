"""The fleet as one spreadsheet tab ("Fleet"): a row per truck, its client carrier and
its driver beside it. Pure functions, no I/O.

People keep the fleet here: they may type a row, change a cell, reorder the columns
(found by header) or add their own. The visible cells are the fleet. The system columns
at the end keep the ids that loads and free-truck marks refer to (`truck_id`,
`carrier_id`, `driver_id`) and whose row it is (`tenant_id`). A typed row leaves them
empty: it gets the ids the config would give (`tr_<unit>`, `cr_mc<MC>`, `dr_<unit>`) and
belongs to the tenant reading it.

A client with several trucks repeats on each of their rows: saving the client rewrites
them all. A client without a truck yet, or a driver without one, has a row of its own.
Removing a client or a driver clears their cells and keeps the id cell, so the truck
still points at them (as in the database) and saving them again fills the cells back.

A row that cannot be read (an unknown equipment, a unit twice) is left out of the
fleet and named in `Fleet.problems`, so one typo does not stop the trucks of the rest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from dispatch.adapters.storage.sheets_layout import EQUIPMENT_NAMES
from dispatch.domain import Carrier, Driver, Truck
from dispatch.domain.models import EQUIPMENT_LABELS, EquipmentType
from dispatch.fleet import carrier_id, driver_id, home_address, slug_id, truck_id
from dispatch.ports.base import ConflictError
from dispatch.ports.fleet import Fleet, FleetKind, FleetRecord, fleet_from, fleet_key

Part = Literal["truck", "carrier", "driver"]

TRUCK_COLUMNS = ("Unit", "Equipment", "Length ft", "Home", "Max deadhead mi", "Min RPM",
                 "Avoid states", "ELD vehicle")  # fmt: skip
CARRIER_COLUMNS = ("Client", "MC", "DOT", "Client email", "Client phone")
DRIVER_COLUMNS = ("Driver", "Driver phone", "Driver Telegram id", "ELD driver")
PART_COLUMNS: dict[Part, tuple[str, ...]] = {
    "truck": TRUCK_COLUMNS,
    "carrier": CARRIER_COLUMNS,
    "driver": DRIVER_COLUMNS,
}
ID_COLUMNS: dict[Part, str] = {"truck": "truck_id", "carrier": "carrier_id", "driver": "driver_id"}
SYSTEM_COLUMNS = (*ID_COLUMNS.values(), "tenant_id", "updated_at")
HEADERS = (*TRUCK_COLUMNS, *CARRIER_COLUMNS, *DRIVER_COLUMNS, *SYSTEM_COLUMNS)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


EQUIPMENT_BY_NAME: dict[str, EquipmentType] = {
    _key(name): kind
    for kind in EquipmentType
    for name in (kind.value, EQUIPMENT_LABELS[kind], EQUIPMENT_NAMES[kind])
} | {"van": EquipmentType.VAN, "refrigerated": EquipmentType.REEFER}


# --- a record as cells --------------------------------------------------------------


def _number(value: float | None) -> str:
    return "" if value is None else str(value)


def truck_cells(truck: Truck) -> dict[str, str]:
    return {
        "Unit": truck.unit_number,
        "Equipment": EQUIPMENT_LABELS[truck.equipment],
        "Length ft": _number(truck.equipment_length_ft),
        "Home": truck.home_base.short() if truck.home_base else "",
        "Max deadhead mi": _number(truck.max_deadhead_miles),
        "Min RPM": _number(truck.min_rpm),
        "Avoid states": ", ".join(truck.avoid_states),
        "ELD vehicle": truck.eld_vehicle_id or "",
    }


def carrier_cells(carrier: Carrier) -> dict[str, str]:
    return {
        "Client": carrier.name,
        "MC": carrier.mc_number or "",
        "DOT": carrier.dot_number or "",
        "Client email": carrier.email or "",
        "Client phone": carrier.phone or "",
    }


def driver_cells(driver: Driver) -> dict[str, str]:
    return {
        "Driver": driver.name,
        "Driver phone": driver.phone or "",
        "Driver Telegram id": driver.telegram_chat_id or "",
        "ELD driver": driver.eld_driver_id or "",
    }


def part_of(record: FleetRecord) -> Part:
    return fleet_key(record)[0]


def cells_of(record: FleetRecord) -> dict[str, str]:
    if isinstance(record, Truck):
        return truck_cells(record)
    if isinstance(record, Carrier):
        return carrier_cells(record)
    return driver_cells(record)


# --- cells as records ---------------------------------------------------------------


class CellError(ValueError):
    def __init__(self, header: str, message: str) -> None:
        super().__init__(f"{header}: {message}")


@dataclass(frozen=True)
class Cells:
    row: list[str]
    cols: dict[str, int]

    def __call__(self, header: str) -> str:
        i = self.cols.get(header)
        return self.row[i].strip() if i is not None and i < len(self.row) else ""

    def optional(self, header: str) -> str | None:
        return self(header) or None

    def any(self, *headers: str) -> bool:
        return any(self(h) for h in headers)


def _figure(cells: Cells, header: str) -> float | None:
    text = re.sub(r"[\s,$]", "", cells(header))
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise CellError(header, f"{cells(header)!r} is not a number") from None
    if value < 0:
        raise CellError(header, "a number of 0 or more")
    return value


def _whole(cells: Cells, header: str) -> int | None:
    value = _figure(cells, header)
    if value is not None and not value.is_integer():
        raise CellError(header, f"{cells(header)!r} is not a whole number")
    return None if value is None else int(value)


def _digits(cells: Cells, header: str, prefix: str) -> str | None:
    text = cells(header)
    if not text:
        return None
    match = re.fullmatch(rf"(?:{prefix})?[\s#:-]*(\d{{1,8}})", text, re.IGNORECASE)
    if match is None:
        raise CellError(header, f"{text!r}: digits only")
    return match.group(1)


def _unit(cells: Cells) -> str:
    return cells("Unit").lstrip("#").strip()  # "#101" is unit 101


def _truck(cells: Cells, ids: dict[Part, str | None]) -> Truck | None:
    unit = _unit(cells)
    if not unit:
        if cells.any(*TRUCK_COLUMNS):
            raise CellError("Unit", "needed for a truck")
        return None
    name = cells("Equipment")
    equipment = EQUIPMENT_BY_NAME.get(_key(name))
    if equipment is None:
        known = ", ".join(EQUIPMENT_LABELS.values())
        raise CellError("Equipment", f"{name!r} is not one of {known}" if name else "needed")
    home = cells("Home")
    base = home_address(home) if home else None
    if home and base is None:
        raise CellError("Home", f'{home!r}: "City, ST" expected')
    states = [s.upper() for s in re.split(r"[\s,;]+", cells("Avoid states")) if s]
    if bad := [s for s in states if not re.fullmatch(r"[A-Z]{2}", s)]:
        raise CellError("Avoid states", f"two-letter state codes expected, not {bad}")
    return Truck(
        id=ids["truck"] or truck_id(unit),
        tenant_id="",  # the reader's (see read_fleet)
        unit_number=unit,
        equipment=equipment,
        equipment_length_ft=_whole(cells, "Length ft"),
        home_base=base,
        eld_vehicle_id=cells.optional("ELD vehicle"),
        max_deadhead_miles=_whole(cells, "Max deadhead mi"),
        min_rpm=_figure(cells, "Min RPM"),
        avoid_states=states,
    )


def _carrier(cells: Cells, ids: dict[Part, str | None]) -> Carrier | None:
    name, mc = cells("Client"), _digits(cells, "MC", "MC")
    if not (name or mc):
        if cells.any(*CARRIER_COLUMNS):
            raise CellError("Client", "a name or an MC number is needed")
        return None
    return Carrier(
        id=ids["carrier"] or (carrier_id(mc) if mc else slug_id("cr", name)),
        tenant_id="",
        name=name or f"MC {mc}",
        mc_number=mc,
        dot_number=_digits(cells, "DOT", "DOT|USDOT"),
        email=cells.optional("Client email"),
        phone=cells.optional("Client phone"),
    )


def _driver(cells: Cells, ids: dict[Part, str | None]) -> Driver | None:
    name = cells("Driver")
    if not name:
        if cells.any(*DRIVER_COLUMNS):
            raise CellError("Driver", "a name is needed")
        return None
    telegram = cells("Driver Telegram id")
    if telegram and not re.fullmatch(r"\d{1,15}", telegram):
        # the value is not repeated: it is meant to be someone's Telegram id
        raise CellError("Driver Telegram id", "digits only (the driver's /start shows it)")
    unit = _unit(cells)
    return Driver(
        id=ids["driver"] or (driver_id(unit) if unit else slug_id("dr", name)),
        tenant_id="",
        name=name,
        phone=cells.optional("Driver phone"),
        telegram_chat_id=telegram or None,
        eld_driver_id=cells.optional("ELD driver"),
    )


@dataclass
class FleetRow:
    """One row of a tenant's: what it holds, and the ids it points at."""

    number: int  # 1-based, as the sheet numbers it
    truck: Truck | None
    carrier: Carrier | None
    driver: Driver | None
    links: dict[Part, str | None]  # the part's id, or the id cell's when the part is empty

    def part(self, part: Part) -> FleetRecord | None:
        return {"truck": self.truck, "carrier": self.carrier, "driver": self.driver}[part]


def parse_row(cells: Cells, number: int, tenant: str) -> FleetRow | None:
    """The row's records, or None for a blank row or another tenant's. Raises
    `CellError` for a cell that does not read."""
    owner = cells("tenant_id")
    if owner and owner != tenant:
        return None
    ids: dict[Part, str | None] = {p: cells.optional(c) for p, c in ID_COLUMNS.items()}
    carrier = _carrier(cells, ids)
    driver = _driver(cells, ids)
    truck = _truck(cells, ids)
    if carrier is not None:
        carrier = carrier.model_copy(update={"tenant_id": tenant})
    if driver is not None:
        driver = driver.model_copy(update={"tenant_id": tenant})
    links: dict[Part, str | None] = {
        "truck": truck.id if truck else None,
        "carrier": carrier.id if carrier else ids["carrier"],
        "driver": driver.id if driver else ids["driver"],
    }
    if truck is not None:
        truck = truck.model_copy(
            update={"tenant_id": tenant, "carrier_id": links["carrier"],
                    "driver_id": links["driver"]}
        )  # fmt: skip
    if truck is None and carrier is None and driver is None and not any(ids.values()):
        return None
    return FleetRow(number, truck, carrier, driver, links)


@dataclass
class FleetSheet:
    """A tenant's rows as read, and the rows that could not be."""

    rows: list[FleetRow] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def records(self) -> list[FleetRecord]:
        """Each record once: the first row that has it counts. Rows that give the same
        record other values, or a unit or an MC number another record has, are problems
        (once: `fleet()` adds them)."""
        return list(self._merged()[0].values())

    def fleet(self) -> Fleet:
        kept, problems = self._merged()
        fleet = fleet_from(kept.values())
        return fleet.model_copy(update={"problems": [*self.problems, *problems]})

    def _merged(self) -> tuple[dict[tuple[FleetKind, str], FleetRecord], list[str]]:
        kept: dict[tuple[FleetKind, str], FleetRecord] = {}
        where: dict[tuple[FleetKind, str], int] = {}  # by id and by key: the row
        problems: list[str] = []
        parts: tuple[Part, ...] = ("truck", "carrier", "driver")
        for row in self.rows:
            for part in parts:
                record = row.part(part)
                if record is None:
                    continue
                kind, key = fleet_key(record)
                by_id, by_key = (kind, f"id:{record.id}"), (kind, f"key:{key}")
                first = where.get(by_id)
                if first is not None and kind != "truck":  # a client or driver repeats
                    if kept[(kind, record.id)] != record:
                        problems.append(f"row {row.number}: {_named(record)} differs from row "
                                        f"{first}; row {first} counts")  # fmt: skip
                    continue
                if (first := first or where.get(by_key)) is not None:  # a truck does not
                    problems.append(f"row {row.number}: {_named(record)} is on row {first} "
                                    f"too; row {first} counts")  # fmt: skip
                    continue
                kept[(kind, record.id)] = record
                where[by_id] = where[by_key] = row.number
        return kept, problems


def _named(record: FleetRecord) -> str:
    if isinstance(record, Truck):
        return f"unit {record.unit_number}"
    if isinstance(record, Carrier):
        return f"client MC {record.mc_number}" if record.mc_number else f"client {record.name}"
    return f"driver {record.name}"


def header_columns(rows: list[list[str]]) -> dict[str, int]:
    header = rows[0] if rows else []
    return {h: i for i, h in enumerate(header) if h}


def read_fleet(rows: list[list[str]], tenant: str) -> FleetSheet:
    """The tenant's fleet from the tab's rows (rows[0] is the header)."""
    cols = header_columns(rows)
    sheet = FleetSheet()
    for number, row in enumerate(rows[1:], start=2):
        try:
            parsed = parse_row(Cells(row, cols), number, tenant)
        except CellError as exc:
            sheet.problems.append(f"row {number}, {exc}; the row is left out")
            continue
        if parsed is not None:
            sheet.rows.append(parsed)
    return sheet


# --- changes ------------------------------------------------------------------------


class FleetGrid:
    """The tab in memory, changed a record at a time; then `writes()` says what to send.

    Only the cells of the changed rows' parts are written; people's own columns and the
    rows of other tenants stay as they are."""

    def __init__(self, rows: list[list[str]], tenant: str, now: str) -> None:
        header = list(rows[0]) if rows else []
        missing = [h for h in HEADERS if h not in header]
        self.header_changed = bool(missing)
        header += missing
        width = max([len(header), *(len(r) for r in rows)])
        self.rows = [header + [""] * (width - len(header))]
        self.rows += [list(r) + [""] * (width - len(r)) for r in rows[1:]]
        self.stored = len(self.rows)  # rows past this one are new
        self.cols = header_columns(self.rows)
        self.tenant, self.now = tenant, now
        self.changed: set[int] = set()

    def sheet(self) -> FleetSheet:
        return read_fleet(self.rows, self.tenant)

    def save(self, record: FleetRecord) -> None:
        kind, key = fleet_key(record)
        before = self.sheet()
        for other in before.records():
            if part_of(other) == kind and other.id != record.id and fleet_key(other)[1] == key:
                raise ConflictError(f"{kind} {key} is in the fleet already ({other.id})")
        if isinstance(record, Truck):
            self._save_truck(record, before)
        else:
            rows = [r.number for r in before.rows if r.links[kind] == record.id]
            for number in rows or [self._new_row()]:
                self._put(number, kind, record)
        self._tidy()

    def remove(self, kind: FleetKind, record_id: str) -> bool:
        before = self.sheet()
        found = False
        for row in before.rows:
            if row.links[kind] != record_id:
                continue
            found = found or row.part(kind) is not None
            self._put(number=row.number, part=kind, record=None)
            if kind != "truck":  # the truck still points at them
                self._set(row.number, ID_COLUMNS[kind], record_id)
        self._tidy()
        return found

    def writes(self) -> tuple[list[tuple[int, list[str]]], list[list[str]]]:
        """(row number, cells) to update in place, and the new rows to append, in order;
        the header is row 1 when it changed. New rows that ended up blank are dropped."""
        if self.header_changed:
            self.changed.add(1)
        update = [(n, self.rows[n - 1]) for n in sorted(self.changed) if n <= self.stored]
        append = [self.rows[n - 1] for n in sorted(self.changed)
                  if n > self.stored and any(self.rows[n - 1])]  # fmt: skip
        return update, append

    # --- implementation ------------------------------------------------------------------

    def _save_truck(self, truck: Truck, before: FleetSheet) -> None:
        known = {(part_of(r), r.id): r for r in before.records()}
        row = next((r for r in before.rows if r.truck and r.truck.id == truck.id), None)
        number = row.number if row else self._new_row()
        self._put(number, "truck", truck)
        links: tuple[tuple[Part, str | None], ...] = (
            ("carrier", truck.carrier_id), ("driver", truck.driver_id)
        )  # fmt: skip
        for part, link in links:
            self._put(number, part, known.get((part, link)) if link else None)
            self._set(number, ID_COLUMNS[part], link or "")
        # a client or driver only this row held stays in the fleet, on a row of its own
        after = {(part_of(r), r.id) for r in self.sheet().records()}
        for lost in [r for k, r in known.items() if k not in after]:
            self._put(self._new_row(), part_of(lost), lost)

    def _tidy(self) -> None:
        """Clear rows without a truck whose client and driver are on a truck's row."""
        sheet = self.sheet()
        on_trucks = [r for r in sheet.rows if r.truck is not None]
        for row in sheet.rows:
            if row.truck is not None:
                continue
            parts = [p for p in (row.carrier, row.driver) if p is not None]
            if all(any(other.part(part_of(p)) == p for other in on_trucks) for p in parts):
                self._clear(row.number)

    def _new_row(self) -> int:
        """A blank row (reused) or one past the end."""
        for number, cells in enumerate(self.rows[1:], start=2):
            if not any(cells) and number not in self.changed:
                return number
        self.rows.append([""] * len(self.rows[0]))
        return len(self.rows)

    def _put(self, number: int, part: Part, record: FleetRecord | None) -> None:
        values: dict[str, str] = cells_of(record) if record else {}
        for header in PART_COLUMNS[part]:
            self._set(number, header, values.get(header, ""))
        self._set(number, ID_COLUMNS[part], record.id if record else "")
        self._set(number, "tenant_id", self.tenant)

    def _set(self, number: int, header: str, value: str) -> None:
        cells = self.rows[number - 1]
        i = self.cols[header]
        if cells[i] != value:
            cells[i] = value
            self.changed.add(number)
        if header != "updated_at" and number in self.changed:
            cells[self.cols["updated_at"]] = self.now

    def _clear(self, number: int) -> None:
        cells = self.rows[number - 1]
        for header in HEADERS:
            cells[self.cols[header]] = ""
        self.changed.add(number)
