"""Load board port (DAT, Truckstop, 123Loadboard, Direct Freight...)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, Field

from dispatch.domain import EquipmentType, LoadPosting
from dispatch.ports.base import Provider


class PostingRequest(BaseModel):
    """Minimal posting contract (mirrors the fields of a typical 'post load' form)."""

    load_id: str
    pickup_date: date
    pickup_hours: str | None = None
    origin: str  # "City, ST"
    destination: str
    drop_off_hours: str | None = None
    full_load: bool = True
    equipment: EquipmentType
    length_ft: int | None = None
    weight_lbs: int | None = None
    rate: Decimal | None = None
    reference_id: str | None = None
    commodity: str | None = None
    contact: str
    comments: str | None = None


class SearchCriteria(BaseModel):
    origin_state: str
    origin_city: str | None = None
    destination_states: list[str] = Field(default_factory=list)
    equipment: EquipmentType
    pickup_date: date
    pickup_date_to: date | None = None  # a window of pickup days; None: that day only
    max_deadhead_miles: int = 150  # the search radius around the origin


class LoadMatch(BaseModel):
    """A load posted on a board. Boards leave out much of it; what is missing stays None."""

    board: str
    external_id: str
    origin: str  # "City, ST"
    destination: str
    pickup_date: date
    delivery_date: date | None = None
    equipment: EquipmentType
    length_ft: int | None = None
    weight_lbs: int | None = None
    rate: Decimal | None = None  # None: "call for rate"
    miles: int | None = None  # loaded miles, as the board gives them
    broker_name: str | None = None
    broker_mc: str | None = None  # digits only
    contact: str | None = None  # the contact line as posted
    contact_email: str | None = None
    contact_phone: str | None = None

    @property
    def match_id(self) -> str:
        return f"{self.board}:{self.external_id}"

    def lane(self) -> str:
        return f"{self.origin} → {self.destination}"


class TruckMatch(BaseModel):
    board: str
    external_id: str
    carrier_name: str
    mc_number: str | None = None
    origin: str
    equipment: EquipmentType
    available_date: date
    contact: str | None = None


class LoadBoard(Provider, Protocol):
    board_name: str  # what its postings carry as `LoadPosting.board`

    async def post_load(self, request: PostingRequest) -> LoadPosting: ...

    async def update_posting(self, posting_id: str, rate: Decimal) -> LoadPosting:
        """Change the rate of a live posting; NotFoundError if it is gone."""
        ...

    async def remove_posting(self, posting_id: str) -> None:
        """Take a posting down; NotFoundError if the board no longer has it."""
        ...

    async def search_loads(self, criteria: SearchCriteria) -> list[LoadMatch]: ...

    async def search_trucks(self, criteria: SearchCriteria) -> list[TruckMatch]: ...
