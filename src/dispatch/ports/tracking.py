"""Shipment visibility (Macropoint, Trucker Tools, project44, FourKites)."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel

from dispatch.ports.base import Provider


class TrackingStatus(BaseModel):
    provider: str
    tracking_id: str
    state: Literal["pending", "tracking", "completed", "failed"]
    last_position: str | None = None
    last_seen_at: AwareDatetime | None = None
    eta: AwareDatetime | None = None


class TrackingProvider(Provider, Protocol):
    async def start_tracking(self, load_id: str, driver_phone: str) -> str: ...

    async def get_status(self, tracking_id: str) -> TrackingStatus: ...
