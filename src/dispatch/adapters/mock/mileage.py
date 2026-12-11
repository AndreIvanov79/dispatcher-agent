from __future__ import annotations

import re
import zlib
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, Port
from dispatch.ports.mileage import RouteEstimate
from dispatch.registry import register

KNOWN_MILES: dict[frozenset[str], int] = {
    frozenset({"baldwinsville, ny", "taunton, ma"}): 305,
}


_ZIP = re.compile(r"\s+\d{5}(?:-\d{4})?$")


def _place(text: str) -> str:
    """'Taunton, MA 02780' and 'Taunton, MA' are the same place here."""
    return _ZIP.sub("", text.lower().strip())


def mock_miles(origin: str, destination: str) -> int:
    """Deterministic pseudo-distance: known pairs, otherwise a stable hash."""
    key = frozenset({_place(origin), _place(destination)})
    if key in KNOWN_MILES:
        return KNOWN_MILES[key]
    return 150 + zlib.crc32("|".join(sorted(key)).encode()) % 1200


@register(Port.MILEAGE, "mock")
class MockMileage(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.MILEAGE})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def get_route(self, origin: str, destination: str) -> RouteEstimate:
        self._record("get_route", origin=origin, destination=destination)
        miles = mock_miles(origin, destination)
        return RouteEstimate(
            provider=self.provider,
            origin=origin,
            destination=destination,
            miles=miles,
            drive_hours=round(miles / 50, 1),
        )
