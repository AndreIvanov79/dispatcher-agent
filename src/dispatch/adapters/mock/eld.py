from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain.models import utcnow
from dispatch.geo import locate
from dispatch.ports.base import Capability, NotFoundError, Port
from dispatch.ports.eld import HoursOfService, VehicleLocation
from dispatch.registry import register


@register(Port.ELD, "mock")
class MockEld(CallRecorder):
    """Positions and hours from the options:
    `vehicles: {veh-101: "Savannah, GA"}` and `hos: {drv-7: {drive: 300, shift: 420,
    cycle: 2400}}` (minutes left). A vehicle not listed is unknown (NotFoundError);
    a driver not listed has a full day (11 h driving, 14 h shift, 70 h cycle)."""

    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.ELD_LOCATION, Capability.ELD_HOS}
    )

    def __init__(
        self,
        vehicles: dict[str, str] | None = None,
        hos: dict[str, dict[str, int]] | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.vehicles = dict(vehicles or {})
        self.hos = dict(hos or {})

    async def get_location(self, vehicle_id: str) -> VehicleLocation:
        self._record("get_location", vehicle_id=vehicle_id)
        place = self.vehicles.get(vehicle_id)
        if place is None:
            raise NotFoundError(f"vehicle {vehicle_id} is not in the ELD")
        lat, lon = locate(place)
        return VehicleLocation(
            vehicle_id=vehicle_id, lat=lat, lon=lon, description=place, recorded_at=utcnow()
        )

    async def get_hos(self, driver_id: str) -> HoursOfService:
        self._record("get_hos", driver_id=driver_id)
        left = self.hos.get(driver_id, {})
        return HoursOfService(
            driver_id=driver_id,
            drive_remaining_min=left.get("drive", 11 * 60),
            shift_remaining_min=left.get("shift", 14 * 60),
            cycle_remaining_min=left.get("cycle", 70 * 60),
        )
