"""Business-data storage port. The tenant picks one primary backend for it."""

from __future__ import annotations

from typing import Protocol

from pydantic import AwareDatetime, BaseModel, Field

from dispatch.domain import Carrier, Load, LoadStatus
from dispatch.ports.base import Provider


class LoadQuery(BaseModel):
    statuses: list[LoadStatus] = Field(default_factory=list)
    shipment_id: str | None = None
    source_message_id: str | None = None
    assigned_dispatcher: str | None = None
    created_after: AwareDatetime | None = Field(
        default=None, description="Only loads created at or after this moment"
    )
    limit: int = 100


class LoadRepository(Provider, Protocol):
    async def get(self, load_id: str) -> Load:
        """Return the load or raise NotFoundError."""
        ...

    async def upsert(self, load: Load, *, expected_version: int | None = None) -> Load:
        """Insert or update. With `expected_version`, raise ConflictError if the stored
        version differs. Returns the stored load with `version` incremented."""
        ...

    async def find(self, query: LoadQuery) -> list[Load]: ...


class CarrierRepository(Provider, Protocol):
    async def get(self, carrier_id: str) -> Carrier: ...

    async def upsert(self, carrier: Carrier) -> Carrier: ...

    async def find_by_mc(self, mc_number: str) -> Carrier | None: ...
