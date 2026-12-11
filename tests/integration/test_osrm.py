"""OSRM mileage adapter against a fake route service."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from dispatch.adapters.mileage.osrm import OsrmMileage
from dispatch.adapters.mock.mileage import MockMileage
from dispatch.config import ProviderConfig
from dispatch.geo import haversine_miles, locate
from dispatch.ports.base import NotFoundError, Port, PortError
from dispatch.registry import create_adapter
from tests.osrm_fake import BASE_URL, DOWN, FakeOsrm

ORIGIN, DESTINATION = "Baldwinsville, NY", "Taunton, MA 02780"


@pytest.fixture
def fake() -> FakeOsrm:
    return FakeOsrm()


@pytest.fixture
async def osrm(fake: FakeOsrm) -> AsyncIterator[OsrmMileage]:
    adapter = OsrmMileage(
        tenant_id="test", base_url=BASE_URL, transport=fake.transport(), retry_delays=(0, 0)
    )
    yield adapter
    await adapter.aclose()


async def test_road_miles_and_hours_from_the_route(osrm: OsrmMileage, fake: FakeOsrm) -> None:
    route = await osrm.get_route(ORIGIN, DESTINATION)

    assert (route.miles, route.drive_hours, route.estimated) == (305, 5.5, False)
    assert (route.provider, route.origin, route.destination) == ("osrm", ORIGIN, DESTINATION)
    (request,) = fake.requests
    (o_lat, o_lon), (d_lat, d_lon) = fake.points(request)
    assert (o_lat, o_lon, d_lat, d_lon) == pytest.approx((*locate(ORIGIN), *locate(DESTINATION)))
    assert request.url.params["overview"] == "false"
    assert request.headers["user-agent"].startswith("dispatch-agent/")
    assert "Baldwinsville" not in str(request.url)  # only coordinates leave the machine


async def test_retries_then_uses_the_route(osrm: OsrmMileage, fake: FakeOsrm) -> None:
    fake.fail = [503, DOWN]

    route = await osrm.get_route(ORIGIN, DESTINATION)

    assert (route.miles, route.estimated) == (305, False)
    assert len(fake.requests) == 3


@pytest.mark.parametrize("failure", [503, 429, DOWN])
async def test_unreachable_server_gives_a_marked_estimate(
    osrm: OsrmMileage, fake: FakeOsrm, failure: int | str
) -> None:
    fake.fail = [failure] * 3

    route = await osrm.get_route(ORIGIN, DESTINATION)

    straight = haversine_miles(locate(ORIGIN), locate(DESTINATION))
    assert route.estimated is True
    assert route.miles == round(straight * 1.18)
    assert route.drive_hours == round(route.miles / 50, 1)
    assert len(fake.requests) == 3  # one try and two retries


async def test_unknown_place_is_not_sent(osrm: OsrmMileage, fake: FakeOsrm) -> None:
    with pytest.raises(NotFoundError, match="Atlantis"):
        await osrm.get_route("Atlantis, NY", DESTINATION)
    assert fake.requests == []


async def test_no_road_route_is_not_found(osrm: OsrmMileage, fake: FakeOsrm) -> None:
    fake.answer = (400, {"code": "NoRoute", "message": "Impossible route between points"})

    with pytest.raises(NotFoundError, match="NoRoute"):
        await osrm.get_route("Honolulu, HI", DESTINATION)
    assert len(fake.requests) == 1


async def test_a_bad_request_is_an_error_not_an_estimate(osrm: OsrmMileage, fake: FakeOsrm) -> None:
    fake.answer = (400, {"code": "InvalidQuery", "message": "Query string malformed"})

    with pytest.raises(PortError, match="InvalidQuery"):
        await osrm.get_route(ORIGIN, DESTINATION)


async def test_registry_builds_it_from_tenant_options(fake: FakeOsrm) -> None:
    config = ProviderConfig(
        provider="osrm",
        options={"base_url": BASE_URL, "circuity": 1.25, "transport": fake.transport()},
    )
    adapter = create_adapter(Port.MILEAGE, config, tenant_id="acme")
    try:
        assert isinstance(adapter, OsrmMileage)
        assert (adapter.tenant_id, adapter.circuity) == ("acme", 1.25)
        assert (await adapter.get_route(ORIGIN, DESTINATION)).miles == 305
    finally:
        await adapter.aclose()


async def test_mock_mileage_is_not_an_estimate() -> None:
    route = await MockMileage().get_route("Baldwinsville, NY", "Taunton, MA")
    assert (route.miles, route.estimated) == (305, False)
