"""Carrier lookup and vetting (FMCSA, Highway, MyCarrierPackets, RMIS...)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from dispatch.domain import VettingReport
from dispatch.ports.base import Provider


class CarrierProfile(BaseModel):
    provider: str
    mc_number: str | None = None
    dot_number: str | None = None
    legal_name: str | None = None
    authority_active: bool | None = None
    insurance_on_file: bool | None = None
    safety_rating: str | None = None
    phone: str | None = None


class CarrierVetting(Provider, Protocol):
    async def lookup(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> CarrierProfile: ...

    async def vet(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> VettingReport: ...
