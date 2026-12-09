"""Schema the extraction agent fills in (native structured output).

Every field is required and nullable: the model must state "unknown" explicitly
(null) instead of silently omitting a key. Times are captured as written (local
wall-clock time) plus a timezone; conversion to aware datetimes happens in code.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EquipmentCode = Literal["V", "R", "F", "SD", "PO", "OT"]


NULL_WORDS = {"none", "null", "n/a", "unknown", ""}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def _null_words(cls, value: Any) -> Any:
        # Weaker models write "None" or "null" as a string; a required field still fails.
        if isinstance(value, str) and value.strip().lower() in NULL_WORDS:
            return None
        return value


class ExtractedStop(_Strict):
    sequence: int = Field(description="1-based stop order")
    type: Literal["pickup", "delivery"]
    facility_account: str | None = Field(description="Shipper's account/location code, if any")
    facility_name: str | None
    address_line: str | None = Field(description="Street address")
    city: str
    state: str = Field(description="Two-letter state code")
    postal_code: str | None
    phone: str | None
    appointment_local: str | None = Field(
        description="Appointment as written, local time, format YYYY-MM-DDTHH:MM, no offset"
    )
    timezone: str | None = Field(
        description="IANA timezone of the appointment, e.g. America/New_York, if stated "
        "('EASTERN TIME') or unambiguous from the location; otherwise null"
    )


class ExtractedReference(_Strict):
    name: str = Field(description="e.g. 'po', 'pymt_ref', 'trip_number', 'gate_check_in'")
    value: str


class ExtractedLoad(_Strict):
    document_type: Literal["load_tender", "rate_confirmation", "load_offer", "other"]
    customer_name: str | None = Field(
        description="Company (shipper or broker) that sent the load, not a person or role"
    )
    shipment_id: str | None = Field(description="Primary shipment/load number")
    references: list[ExtractedReference]
    equipment: EquipmentCode | None = Field(
        description="V=dry van (also 'DRY'), R=reefer, F=flatbed, SD=step deck, "
        "PO=power only, OT=other"
    )
    commodity: str | None
    weight_lbs: int | None
    linehaul_rate_usd: float | None = Field(description="Linehaul rate in USD, without fuel")
    response_required_by_local: str | None = Field(
        description="Deadline to accept the tender, local time, YYYY-MM-DDTHH:MM"
    )
    response_timezone: str | None = Field(description="IANA timezone of the deadline")
    stops: list[ExtractedStop]
    special_instructions: list[str]
    low_confidence_fields: list[str] = Field(
        description="Names of fields you are unsure about or had to infer"
    )


def is_complete(extracted: ExtractedLoad) -> bool:
    """Enough to price and post: id, equipment, a dated pickup and a delivery."""
    pickups = [s for s in extracted.stops if s.type == "pickup"]
    deliveries = [s for s in extracted.stops if s.type == "delivery"]
    return bool(
        extracted.shipment_id
        and extracted.equipment
        and pickups
        and deliveries
        and pickups[0].appointment_local
    )
