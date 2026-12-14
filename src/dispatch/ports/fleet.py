"""The fleet we dispatch (direction carrier): client carriers, their trucks, drivers.

Read-only: where the fleet is kept (the tenant config plus .env, or the main
database) is the source's business; flows get a snapshot."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from dispatch.domain import Carrier, Driver, Truck


class Fleet(BaseModel):
    carriers: list[Carrier] = Field(default_factory=list)
    trucks: list[Truck] = Field(default_factory=list)
    drivers: list[Driver] = Field(default_factory=list)
    # rows of the source that could not be read (a Sheets tab people type into), left
    # out of the lists above: /fleet and `dispatch-spike fleet show` name them
    problems: list[str] = Field(default_factory=list)

    def truck(self, ref: str) -> Truck | None:
        """A truck by its id or unit number (case ignored, `#` allowed)."""
        ref = ref.strip().lstrip("#").casefold()
        return next(
            (t for t in self.trucks if ref in (t.id.casefold(), t.unit_number.casefold())), None
        )

    def carrier_of(self, truck: Truck) -> Carrier | None:
        return next((c for c in self.carriers if c.id == truck.carrier_id), None)

    def driver_of(self, truck: Truck) -> Driver | None:
        return next((d for d in self.drivers if d.id == truck.driver_id), None)

    def driver_by_telegram(self, user_id: int) -> Driver | None:
        return next((d for d in self.drivers if d.telegram_chat_id == str(user_id)), None)

    def trucks_of(self, carrier: Carrier) -> list[Truck]:
        return [t for t in self.trucks if t.carrier_id == carrier.id]


class FleetSource(Protocol):
    async def fleet(self) -> Fleet:
        """The fleet as it is now."""
        ...


FleetKind = Literal["carrier", "truck", "driver"]
FleetRecord = Carrier | Truck | Driver


def fleet_key(record: FleetRecord) -> tuple[FleetKind, str]:
    """What must not repeat within a tenant's fleet: a truck's unit number (case
    ignored), a client carrier's MC number. Drivers only by id."""
    if isinstance(record, Truck):
        return "truck", record.unit_number.strip().lstrip("#").casefold()
    if isinstance(record, Carrier):
        return "carrier", record.mc_number or record.id
    return "driver", record.id


class FleetStore(FleetSource, Protocol):
    """A fleet kept in the main storage (DISPATCH_FLEET_SOURCE=storage): read as one
    snapshot, changed one record at a time. Saving a record whose unit or MC number
    another record of the tenant has raises `ConflictError`."""

    async def save_fleet_record(self, record: FleetRecord) -> FleetRecord: ...

    async def remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        """Whether there was one."""
        ...


def fleet_from(records: Iterable[FleetRecord]) -> Fleet:
    """A snapshot of stored records, in the order of their keys (unit, MC)."""
    ordered = sorted(records, key=fleet_key)
    return Fleet(
        carriers=[r for r in ordered if isinstance(r, Carrier)],
        trucks=[r for r in ordered if isinstance(r, Truck)],
        drivers=[r for r in ordered if isinstance(r, Driver)],
    )
