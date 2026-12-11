"""Carrier lookup and vetting (FMCSA, Highway, MyCarrierPackets, RMIS...)."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from pydantic import BaseModel

from dispatch.domain import Address, VettingReport
from dispatch.ports.base import Provider


class CarrierProfile(BaseModel):
    """What a provider knows about a carrier. Fields a provider does not give stay None."""

    provider: str
    mc_number: str | None = None
    dot_number: str | None = None
    legal_name: str | None = None
    dba_name: str | None = None
    allowed_to_operate: bool | None = None
    authority_active: bool | None = None
    authority_status: str | None = None  # "active", "inactive" or "none"
    authority_granted_on: date | None = None
    out_of_service: bool | None = None
    out_of_service_date: date | None = None
    safety_rating: str | None = None  # "satisfactory", "conditional", "unsatisfactory", "unrated"
    safety_rating_date: date | None = None
    insurance_on_file: bool | None = None
    bipd_on_file_usd: int | None = None  # bodily injury / property damage liability
    bipd_required_usd: int | None = None
    physical_address: Address | None = None
    phone: str | None = None
    email: str | None = None


class CarrierVetting(Provider, Protocol):
    async def lookup(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> CarrierProfile: ...

    async def vet(
        self,
        *,
        mc_number: str | None = None,
        dot_number: str | None = None,
        contact_email: str | None = None,  # the address the carrier wrote from, if known
    ) -> VettingReport: ...
