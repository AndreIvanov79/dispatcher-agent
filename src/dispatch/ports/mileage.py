"""Practical miles between two points (OSRM, Google Routes, PC*MILER)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from dispatch.ports.base import Provider


class RouteEstimate(BaseModel):
    provider: str
    origin: str
    destination: str
    miles: int
    drive_hours: float
    estimated: bool = False  # straight line × circuity: the routing service was unreachable


class MileageProvider(Provider, Protocol):
    async def get_route(self, origin: str, destination: str) -> RouteEstimate: ...
