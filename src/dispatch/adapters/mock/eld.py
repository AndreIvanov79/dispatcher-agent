from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain.models import utcnow
from dispatch.ports.base import Capability, Port
from dispatch.ports.eld import HoursOfService, VehicleLocation
from dispatch.registry import register


@register(Port.ELD, "mock")
class MockEld(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.ELD_LOCATION, Capability.ELD_HOS}
    )

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def get_location(self, vehicle_id: str) -> VehicleLocation:
        self._record("get_location", vehicle_id=vehicle_id)
        return VehicleLocation(
            vehicle_id=vehicle_id,
            lat=42.36,
            lon=-71.06,
            description="Boston, MA",
            recorded_at=utcnow(),
        )

    async def get_hos(self, driver_id: str) -> HoursOfService:
        self._record("get_hos", driver_id=driver_id)
        return HoursOfService(
            driver_id=driver_id,
            drive_remaining_min=8 * 60,
            shift_remaining_min=10 * 60,
            cycle_remaining_min=40 * 60,
        )
