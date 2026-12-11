"""One real route from the public OSRM server. Free; it receives two coordinates only."""

from __future__ import annotations

import pytest

from dispatch.adapters.mileage.osrm import OsrmMileage

pytestmark = pytest.mark.live


async def test_road_miles_between_two_cities() -> None:
    osrm = OsrmMileage(tenant_id="live")
    try:
        route = await osrm.get_route("Baldwinsville, NY", "Taunton, MA")
    finally:
        await osrm.aclose()

    assert route.estimated is False, "the server was not reached; this is the fallback"
    assert 280 < route.miles < 360
    assert 4 < route.drive_hours < 7
