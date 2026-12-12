"""Business-data storage port. The tenant picks one primary backend for it."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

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


@runtime_checkable
class CarrierRepository(Protocol):
    """Carriers we dealt with, kept by the same backend as the loads when it can
    (`Capability.CARRIERS`): a vetting is reused while it is fresh."""

    async def upsert_carrier(self, carrier: Carrier) -> Carrier: ...

    async def find_carrier(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> Carrier | None:
        """By MC number, else by DOT number; None when unknown."""
        ...
