"""Own-fleet telematics (Motive, Samsara, Geotab): positions and hours of service."""

from __future__ import annotations

from typing import Protocol

from pydantic import AwareDatetime, BaseModel

from dispatch.ports.base import Provider


class VehicleLocation(BaseModel):
    vehicle_id: str
    lat: float
    lon: float
    description: str | None = None
    recorded_at: AwareDatetime


class HoursOfService(BaseModel):
    driver_id: str
    drive_remaining_min: int
    shift_remaining_min: int
    cycle_remaining_min: int


class EldProvider(Provider, Protocol):
    async def get_location(self, vehicle_id: str) -> VehicleLocation: ...

    async def get_hos(self, driver_id: str) -> HoursOfService: ...
