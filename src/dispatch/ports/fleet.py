"""The fleet we dispatch (direction carrier): client carriers, their trucks, drivers.

Read-only: where the fleet is kept (the tenant config plus .env, or the main
database) is the source's business; flows get a snapshot."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from dispatch.domain import Carrier, Driver, Truck


class Fleet(BaseModel):
    carriers: list[Carrier] = Field(default_factory=list)
    trucks: list[Truck] = Field(default_factory=list)
    drivers: list[Driver] = Field(default_factory=list)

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
