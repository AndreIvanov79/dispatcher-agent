"""The price check over providers: road miles, the market rate and our own bookings."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from dispatch.adapters.mileage.osrm import OsrmMileage
from dispatch.config import TenantConfig
from dispatch.domain import EquipmentType, Load, LoadStatus, Miles, Rates
from dispatch.extraction import run_template_parsers
from dispatch.extraction.mapping import to_load
from dispatch.ports.base import Port
from dispatch.pricing import price_load
from dispatch.registry import Providers, build_providers
from tests.conftest import fixture_text
from tests.osrm_fake import BASE_URL, DOWN, FakeOsrm

NOW = datetime(2026, 12, 11, 15, 0, tzinfo=UTC)


def tender(tenant: str = "test") -> Load:
    parsed = run_template_parsers(fixture_text("tender_starred_anon.txt"))
    assert parsed is not None
    return to_load(parsed[1], tenant_id=tenant)  # Baldwinsville, NY → Taunton, MA, dry van


def booked(load: Load, rate: int, *, days_ago: int, **changes: object) -> Load:
    """An earlier load like `load`, booked with a carrier at `rate`."""
    return load.model_copy(
        update={
            "id": f"ld_{rate:020d}",
            "status": LoadStatus.BOOKED,
            "rates": Rates(buy_rate=Decimal(rate)),
            "created_at": NOW - timedelta(days=days_ago),
            **changes,
        }
    )


@pytest.fixture
async def providers(config: TenantConfig) -> AsyncIterator[Providers]:
    yield build_providers(config)


async def test_miles_market_and_our_own_bookings(
    providers: Providers, config: TenantConfig
) -> None:
    load = tender()
    for rate, days in ((650, 10), (700, 30), (720, 60)):
        await providers.storage.upsert(booked(load, rate, days_ago=days))
    await providers.storage.upsert(booked(load, 100, days_ago=200))  # too old
    await providers.storage.upsert(booked(load, 999, days_ago=5, equipment=EquipmentType.REEFER))
    unbooked = booked(load, 555, days_ago=5, status=LoadStatus.POSTED)  # a target, not a fact
    await providers.storage.upsert(unbooked)

    price = await price_load(providers, config.pricing, load, now=NOW)

    assert price.miles == Miles(miles=305, source="mock")  # the ZIP does not confuse it
    assert price.market is not None and price.market.avg == 732
    assert (price.history.loads, price.history.median) == (3, 700)
    assert price.expected_cost == 716  # the market average and our median, halved
    assert price.decision == "accept"


async def test_road_miles_from_osrm_and_an_estimate_when_it_is_down(
    providers: Providers, config: TenantConfig
) -> None:
    fake = FakeOsrm(meters=490_850.0)
    osrm = OsrmMileage(tenant_id="test", base_url=BASE_URL, transport=fake.transport(),
                       retry_delays=())  # fmt: skip
    providers.by_port[Port.MILEAGE] = [osrm]
    try:
        price = await price_load(providers, config.pricing, tender(), now=NOW)
        assert price.miles == Miles(miles=305, source="osrm")
        fake.fail = [DOWN]
        down = await price_load(providers, config.pricing, tender(), now=NOW)
    finally:
        await osrm.aclose()
    assert down.miles is not None and down.miles.estimated
    assert down.reasons[-1].endswith("is a straight-line estimate: routing was down")


async def test_an_unknown_place_falls_back_to_the_rate_providers_miles(
    providers: Providers, config: TenantConfig
) -> None:
    load = tender()
    origin = load.stops[0]
    nowhere = origin.facility.address.model_copy(update={"city": "Nowhere", "postal_code": None})
    stops = [origin.model_copy(update={"facility": origin.facility.model_copy(
        update={"address": nowhere})}), *load.stops[1:]]  # fmt: skip
    osrm = OsrmMileage(tenant_id="test", base_url=BASE_URL, transport=FakeOsrm().transport())
    providers.by_port[Port.MILEAGE] = [osrm]
    try:
        price = await price_load(
            providers, config.pricing, load.model_copy(update={"stops": stops}), now=NOW
        )
    finally:
        await osrm.aclose()
    assert price.miles is not None and price.miles.source == "mock"  # the rate provider's


async def test_a_load_without_a_lane_is_left_to_a_person(
    providers: Providers, config: TenantConfig
) -> None:
    load = tender().model_copy(update={"equipment": None})
    price = await price_load(providers, config.pricing, load, now=NOW)
    assert price.decision == "review"
    assert price.reasons == ["the load has no origin, destination or equipment to price"]
    assert price.market is None and price.target_buy is None
