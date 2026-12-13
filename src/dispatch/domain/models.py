"""Core domain entities.

All datetimes are timezone-aware: tenders quote local times ("EASTERN TIME",
"CENTRAL TIME"), and mixing naive times across stops silently breaks ETAs.
Money is `Decimal`, never float.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from dispatch.domain.pricing import PriceRecommendation
from dispatch.domain.status import LoadStatus


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Direction(StrEnum):
    BROKERED = "brokered"  # we cover a shipper's tender with an outside carrier
    CARRIER = "carrier"  # we haul a broker's load with our own truck


class EquipmentType(StrEnum):
    VAN = "V"
    REEFER = "R"
    FLATBED = "F"
    STEP_DECK = "SD"
    POWER_ONLY = "PO"
    OTHER = "OT"


EQUIPMENT_LABELS = {
    EquipmentType.VAN: "Dry van",
    EquipmentType.REEFER: "Reefer",
    EquipmentType.FLATBED: "Flatbed",
    EquipmentType.STEP_DECK: "Step deck",
    EquipmentType.POWER_ONLY: "Power only",
    EquipmentType.OTHER: "Other equipment",
}


class StopType(StrEnum):
    PICKUP = "pickup"
    DELIVERY = "delivery"


class Address(_Model):
    line1: str | None = None
    line2: str | None = None
    city: str
    state: str = Field(min_length=2, max_length=2, description="Two-letter state/province code")
    postal_code: str | None = None
    country: str = "US"

    @field_validator("state")
    @classmethod
    def _upper_state(cls, v: str) -> str:
        return v.upper()

    @field_validator("city")
    @classmethod
    def _clean_city(cls, v: str) -> str:
        return " ".join(v.split()).title()

    def short(self) -> str:
        return f"{self.city}, {self.state}"


class Facility(_Model):
    account: str | None = None
    name: str | None = None
    address: Address
    phone: str | None = None


class TimeWindow(_Model):
    start: AwareDatetime
    end: AwareDatetime | None = None

    @model_validator(mode="after")
    def _ordered(self) -> TimeWindow:
        if self.end is not None and self.end < self.start:
            raise ValueError("time window end is before start")
        return self


class Stop(_Model):
    seq: int = Field(ge=1)
    type: StopType
    facility: Facility
    appointment: TimeWindow | None = None
    reference: str | None = None
    notes: str | None = None


class Accessorial(_Model):
    code: str  # e.g. "detention", "lumper", "stop_off"
    amount: Decimal


class Rates(_Model):
    currency: str = "USD"
    linehaul: Decimal | None = None
    fuel_surcharge: Decimal | None = None
    accessorials: list[Accessorial] = Field(default_factory=list)
    buy_rate: Decimal | None = None  # what we pay the carrier (brokered)
    sell_rate: Decimal | None = None  # what the customer pays us

    @property
    def margin(self) -> Decimal | None:
        if self.buy_rate is None or self.sell_rate is None:
            return None
        return self.sell_rate - self.buy_rate


class LoadRefs(_Model):
    shipment_id: str | None = None
    po_numbers: list[str] = Field(default_factory=list)
    pymt_ref: str | None = None
    trip_number: str | None = None
    gate_check_in: str | None = None
    extra: dict[str, str] = Field(default_factory=dict)


class SourceRef(_Model):
    channel: Literal["email", "edi", "manual", "loadboard", "telegram"]
    message_id: str | None = None
    sender: str | None = None
    subject: str | None = None
    thread_id: str | None = None
    received_at: AwareDatetime | None = None


class DocumentRef(_Model):
    """A file kept for a load: the load sheet, the tender as received, a rate con, a POD."""

    kind: str  # load_sheet | tender | rate_confirmation | bol | pod | invoice | attachment
    filename: str
    mime_type: str
    location: str  # where the document store keeps it (a relative path for the local store)
    sha256: str
    size: int
    created_at: AwareDatetime = Field(default_factory=utcnow)


class Load(_Model):
    id: str = Field(default_factory=lambda: new_id("ld"))
    tenant_id: str
    direction: Direction
    status: LoadStatus = LoadStatus.NEW
    hold_from: LoadStatus | None = None
    customer_name: str | None = None
    refs: LoadRefs = Field(default_factory=LoadRefs)
    equipment: EquipmentType | None = None
    equipment_length_ft: int | None = Field(default=None, ge=1, le=60)
    commodity: str | None = None
    weight_lbs: int | None = Field(default=None, ge=0)
    stops: list[Stop] = Field(default_factory=list)
    rates: Rates = Field(default_factory=Rates)
    pricing: PriceRecommendation | None = None  # the latest price check (brokered)
    response_required_by: AwareDatetime | None = None
    assigned_dispatcher: str | None = None
    source: SourceRef | None = None
    postings: list[LoadPosting] = Field(default_factory=list)
    offers: list[Offer] = Field(default_factory=list)
    carrier: BookedCarrier | None = None  # set when a carrier is booked
    truck: TruckAssignment | None = None  # direction carrier: whose truck hauls it
    documents: list[DocumentRef] = Field(default_factory=list)
    low_confidence_fields: list[str] = Field(default_factory=list)
    notes: str | None = None
    version: int = 0
    created_at: AwareDatetime = Field(default_factory=utcnow)
    updated_at: AwareDatetime = Field(default_factory=utcnow)

    @field_validator("stops")
    @classmethod
    def _stops_sequenced(cls, stops: list[Stop]) -> list[Stop]:
        seqs = [s.seq for s in stops]
        if len(set(seqs)) != len(seqs):
            raise ValueError("stop sequence numbers must be unique")
        return sorted(stops, key=lambda s: s.seq)

    @property
    def origin(self) -> Stop | None:
        return next((s for s in self.stops if s.type is StopType.PICKUP), None)

    @property
    def destination(self) -> Stop | None:
        return next((s for s in reversed(self.stops) if s.type is StopType.DELIVERY), None)

    def lane(self) -> str:
        o, d = self.origin, self.destination
        origin = o.facility.address.short() if o else "?"
        destination = d.facility.address.short() if d else "?"
        return f"{origin} → {destination}"


class VettingVerdict(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class VettingReport(_Model):
    mc_number: str | None = None
    dot_number: str | None = None
    legal_name: str | None = None
    verdict: VettingVerdict
    reasons: list[str] = Field(default_factory=list)
    provider: str
    checked_at: AwareDatetime = Field(default_factory=utcnow)


class Carrier(_Model):
    id: str = Field(default_factory=lambda: new_id("cr"))
    tenant_id: str
    name: str
    mc_number: str | None = None
    dot_number: str | None = None
    email: str | None = None
    phone: str | None = None
    last_vetting: VettingReport | None = None


class Truck(_Model):
    id: str = Field(default_factory=lambda: new_id("tr"))
    tenant_id: str
    unit_number: str
    equipment: EquipmentType
    equipment_length_ft: int | None = None
    home_base: Address | None = None
    eld_vehicle_id: str | None = None
    carrier_id: str | None = None  # the client carrier it runs for (dispatch service)
    driver_id: str | None = None
    max_deadhead_miles: int | None = None  # its own limits; None: the tenant's
    min_rpm: float | None = None
    avoid_states: list[str] = Field(default_factory=list)

    def label(self) -> str:
        length = f"{self.equipment_length_ft}' " if self.equipment_length_ft else ""
        return f"truck {self.unit_number} ({length}{EQUIPMENT_LABELS[self.equipment]})"


class Driver(_Model):
    id: str = Field(default_factory=lambda: new_id("dr"))
    tenant_id: str
    name: str
    phone: str | None = None
    telegram_chat_id: str | None = None
    eld_driver_id: str | None = None


AvailabilityStatus = Literal["open", "booked", "cancelled", "expired"]


class Availability(_Model):
    """A truck marked free (`/free`): where, from when, and who said so. One open at a
    time per truck; it closes when the truck is booked, marked busy or free again."""

    id: str = Field(default_factory=lambda: new_id("av"))
    tenant_id: str
    truck_id: str
    unit_number: str
    place: str  # "City, ST"
    available_from: AwareDatetime
    set_by: str | None = None  # the dispatcher: the truck's cards go to them
    status: AvailabilityStatus = "open"
    load_id: str | None = None  # the load it was booked with
    created_at: AwareDatetime = Field(default_factory=utcnow)
    closed_at: AwareDatetime | None = None


class LoadPosting(_Model):
    load_id: str
    board: str
    posting_id: str
    rate: Decimal | None = None
    status: Literal["active", "removed", "expired"] = "active"
    posted_at: AwareDatetime = Field(default_factory=utcnow)


class Offer(_Model):
    """A carrier's price to haul one of our loads."""

    id: str = Field(default_factory=lambda: new_id("of"))
    load_id: str
    party_name: str
    mc_number: str | None = None
    dot_number: str | None = None
    amount: Decimal = Field(gt=0)
    channel: Literal["email", "telegram", "sms", "loadboard", "phone"]
    contact_email: str | None = None
    contact_phone: str | None = None
    message_id: str | None = None  # the email it came in
    entered_by: str | None = None  # the dispatcher who typed it in
    notes: str | None = None  # the carrier's conditions, in a few words
    expires_at: AwareDatetime | None = None
    received_at: AwareDatetime = Field(default_factory=utcnow)
    vetting: VettingReport | None = None  # the carrier, checked when the offer came in
    countered: Decimal | None = None  # what we answered with, if we did
    countered_at: AwareDatetime | None = None

    def carrier(self) -> str:
        ids = [f"MC {self.mc_number}" if self.mc_number else "",
               f"DOT {self.dot_number}" if self.dot_number else ""]  # fmt: skip
        known = ", ".join(i for i in ids if i)
        if known and self.party_name not in known:
            return f"{self.party_name} ({known})"
        return known or self.party_name


class TruckAssignment(_Model):
    """The truck of ours that hauls a load (direction carrier), with its driver and the
    client carrier it belongs to. Names and chat ids stay in the fleet, not here."""

    truck_id: str
    unit_number: str
    driver_id: str | None = None
    carrier_mc: str | None = None  # the client carrier, by MC number
    availability_id: str | None = None  # the `/free` it was booked from


# Load references LoadPosting, Offer, BookedCarrier and TruckAssignment, declared after it.
class BookedCarrier(_Model):
    """Who hauls the load and for what: a snapshot of the offer taken (brokered), or of
    our client carrier whose truck hauls it (direction carrier: no offer)."""

    offer_id: str | None = None
    name: str
    mc_number: str | None = None
    dot_number: str | None = None
    email: str | None = None
    phone: str | None = None
    rate: Decimal
    vetting: VettingReport | None = None
    booked_at: AwareDatetime = Field(default_factory=utcnow)

    def label(self) -> str:
        ids = [f"MC {self.mc_number}" if self.mc_number else "",
               f"DOT {self.dot_number}" if self.dot_number else ""]  # fmt: skip
        known = ", ".join(i for i in ids if i)
        return f"{self.name} ({known})" if known and self.name not in known else self.name


Load.model_rebuild()
