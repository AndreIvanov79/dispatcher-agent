"""Gathers the facts a price recommendation needs (see domain.pricing): road miles, the
market rate for the lane and what we paid carriers on similar loads lately."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from dispatch.domain import (
    LaneHistory,
    Load,
    LoadStatus,
    MarketView,
    Miles,
    PriceRecommendation,
    PricingSettings,
    Stop,
)
from dispatch.domain.pricing import history_of, recommend, same_lane
from dispatch.ports.base import Capability, NotFoundError, Port, PortError
from dispatch.ports.rates import MarketRate, lane_for_load
from dispatch.ports.storage import LoadQuery, LoadRepository
from dispatch.registry import Providers

log = logging.getLogger(__name__)

# a carrier was booked: what we paid is a fact, not a target
BOOKED = [
    LoadStatus.BOOKED,
    LoadStatus.DISPATCHED,
    LoadStatus.AT_PICKUP,
    LoadStatus.IN_TRANSIT,
    LoadStatus.AT_DELIVERY,
    LoadStatus.DELIVERED,
    LoadStatus.POD_RECEIVED,
    LoadStatus.INVOICED,
    LoadStatus.PAID,
]
HISTORY_LIMIT = 1000


def sell_rate(load: Load) -> Decimal | None:
    """What the shipper pays."""
    return load.rates.sell_rate or load.rates.linehaul


def place(stop: Stop) -> str:
    """'City, ST 12345' for routing: the ZIP places it better than the city."""
    address = stop.facility.address
    zip5 = (address.postal_code or "").strip()[:5]
    return f"{address.short()} {zip5}" if zip5.isdigit() and len(zip5) == 5 else address.short()


async def price_load(
    providers: Providers,
    settings: PricingSettings,
    load: Load,
    *,
    now: datetime | None = None,
) -> PriceRecommendation:
    now = now or datetime.now(UTC)
    history = await lane_history(providers.storage, load, settings.history_days, now)
    try:
        lane = lane_for_load(load)
    except ValueError:
        return recommend(
            sell_rate=sell_rate(load),
            market=None,
            miles=None,
            history=history,
            settings=settings,
            missing="the load has no origin, destination or equipment to price",
        )
    market = None
    rate = None
    if found := providers.with_capability(Port.RATES, Capability.MARKET_RATE):
        try:
            rate = await found[0].get_market_rate(lane)
        except NotFoundError as exc:  # no market data for the lane; other failures retry
            log.info("no market rate for %s: %s", lane, exc)
        if rate is not None:
            market = MarketView(
                provider=rate.provider,
                low=rate.total_low,
                avg=rate.total_avg,
                high=rate.total_high,
                sample_size=rate.sample_size,
            )
    return recommend(
        sell_rate=sell_rate(load),
        market=market,
        miles=await _miles(providers, load, rate),
        history=history,
        settings=settings,
    )


async def _miles(providers: Providers, load: Load, rate: MarketRate | None) -> Miles | None:
    """Road miles from the mileage provider; the rate provider's own miles if it has none."""
    fallback = Miles(miles=rate.miles, source=rate.provider) if rate is not None else None
    found = providers.with_capability(Port.MILEAGE, Capability.MILEAGE)
    origin, destination = load.origin, load.destination
    if not found or origin is None or destination is None:
        return fallback
    try:
        route = await found[0].get_route(place(origin), place(destination))
    except PortError as exc:  # an unknown place, routing down for good
        log.warning("no road miles for %s: %s", load.lane(), exc)
        return fallback
    return Miles(miles=route.miles, source=route.provider, estimated=route.estimated)


async def lane_history(
    storage: LoadRepository, load: Load, days: int, now: datetime
) -> LaneHistory:
    since = now - timedelta(days=days)
    found = await storage.find(LoadQuery(statuses=BOOKED, created_after=since, limit=HISTORY_LIMIT))
    rates = [
        other.rates.buy_rate
        for other in found
        if other.id != load.id and other.rates.buy_rate is not None and same_lane(other, load)
    ]
    return history_of(rates, days)
