"""Market rate port (DAT RateView, Truckstop Rate Insights, own history)."""

from __future__ import annotations

from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel

from dispatch.domain import EquipmentType, Load
from dispatch.ports.base import Provider


class Lane(BaseModel):
    origin: str  # "City, ST"
    destination: str
    equipment: EquipmentType


class MarketRate(BaseModel):
    provider: str
    lane: Lane
    rate_per_mile: Decimal
    total_low: Decimal
    total_avg: Decimal
    total_high: Decimal
    miles: int
    sample_size: int | None = None


class RateProvider(Provider, Protocol):
    async def get_market_rate(self, lane: Lane) -> MarketRate: ...


def lane_for_load(load: Load) -> Lane:
    if not (load.origin and load.destination and load.equipment):
        raise ValueError("load needs an origin, a destination and equipment to be priced")
    return Lane(
        origin=load.origin.facility.address.short(),
        destination=load.destination.facility.address.short(),
        equipment=load.equipment,
    )
