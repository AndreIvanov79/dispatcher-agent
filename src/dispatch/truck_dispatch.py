"""Loads for a free truck, found and ranked by code (direction carrier).

For each load on the boards: empty miles to the pickup (offline, the straight line
times the usual detour), loaded miles, $/mile loaded and all-in, the rate against the
market, whether the driver makes the pickup and delivery on their hours, and whether
the broker may operate (authority active, not out of service: broker rules, not the
carrier vetting, which fails anyone without cargo insurance). Loads that break a
rule are set aside with the reason; the rest get points and a bid the code computes.
The best few get a count of reloads out of their delivery city.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import ROUND_CEILING, Decimal
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from dispatch.config import TruckDispatchSettings
from dispatch.domain import Availability, EquipmentType, Truck
from dispatch.domain.models import utcnow
from dispatch.domain.timezones import tz_for_state
from dispatch.geo import LatLon, locate, road_miles_estimate
from dispatch.geo.places import split_city_state
from dispatch.ports.base import Capability, NotFoundError, Port, PortError
from dispatch.ports.eld import HoursOfService
from dispatch.ports.fleet import Fleet
from dispatch.ports.loadboard import LoadMatch, SearchCriteria
from dispatch.ports.rates import Lane
from dispatch.registry import Providers

log = logging.getLogger(__name__)

AVERAGE_MPH = 50  # door to door, with fuel and traffic
DRIVE_MIN = 11 * 60  # hours of service: driving per day, then a 10 hour break
BREAK_MIN = 10 * 60
PICKUP_BY = time(18, 0)  # the latest a pickup day's freight is loaded, local time
RELOAD_RADIUS = 75
MARKET_POINTS_CAP = 30

BrokerCheck = Literal["ok", "unchecked"]


class Candidate(BaseModel):
    """A load the truck could take, with what the code made of it."""

    match_id: str
    match: LoadMatch
    deadhead_miles: int
    loaded_miles: int
    miles_estimated: bool = False  # the board gave no loaded miles
    rate: Decimal  # posted, or the bid when nothing is posted
    bid: Decimal  # what we offer the broker
    rpm: float  # $ per loaded mile
    all_in_rpm: float  # $ per mile, empty miles included
    market_rpm: float | None = None
    market_pct: float | None = None  # rpm / market rpm - 1
    reloads: int | None = None  # loads out of the delivery city (only the best get one)
    pickup_eta: AwareDatetime | None = None
    broker_check: BrokerCheck = "unchecked"
    score: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class Excluded(BaseModel):
    match_id: str
    lane: str
    reason: str


class Shortlist(BaseModel):
    availability_id: str
    truck_id: str
    unit_number: str
    place: str
    made_at: AwareDatetime
    searched: int  # loads the boards returned
    picks: list[Candidate] = Field(default_factory=list)  # best first
    excluded: list[Excluded] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # what could not be checked

    def pick(self, number: int) -> Candidate | None:
        """#1 is the best."""
        return self.picks[number - 1] if 1 <= number <= len(self.picks) else None

    def candidate(self, match_id: str) -> Candidate | None:
        return next((c for c in self.picks if c.match_id == match_id), None)


def _money(amount: Decimal) -> Decimal:
    """Up to the next $25, as bids are written."""
    return (amount / 25).to_integral_value(rounding=ROUND_CEILING) * 25


def _point(place: str) -> LatLon | None:
    try:
        return locate(place)
    except NotFoundError:
        return None


def _zone_of(place: str) -> tzinfo:
    parsed = split_city_state(place)
    return tz_for_state(parsed[1] if parsed else None) or UTC


def _drive(start: datetime, miles: int, drive_left_min: int) -> datetime:
    """When a driver starting now with this much driving left gets there: a 10 hour
    break whenever the day's 11 hours run out."""
    need = miles / AVERAGE_MPH * 60
    breaks = 0 if need <= drive_left_min else math.ceil((need - drive_left_min) / DRIVE_MIN)
    return start + timedelta(minutes=need + breaks * BREAK_MIN)


def _left_after(drive_left_min: int, miles: int) -> int:
    """Driving left on arrival, after the breaks the trip took."""
    need = round(miles / AVERAGE_MPH * 60)
    if need <= drive_left_min:
        return drive_left_min - need
    over = (need - drive_left_min) % DRIVE_MIN
    return DRIVE_MIN - over if over else 0


def _by_day_end(day: date, place: str, at: time) -> datetime:
    zone = _zone_of(place)
    return datetime.combine(day, at, tzinfo=zone)


def _local(when: datetime, place: str) -> str:
    return f"{when.astimezone(_zone_of(place)):%m/%d %H:%M}"


class _Limits:
    def __init__(self, settings: TruckDispatchSettings, truck: Truck) -> None:
        self.deadhead = (
            truck.max_deadhead_miles
            if truck.max_deadhead_miles is not None
            else settings.max_deadhead_miles
        )
        self.min_rpm = truck.min_rpm if truck.min_rpm is not None else settings.min_rpm
        self.avoid = {s.upper() for s in truck.avoid_states}


async def _search(
    providers: Providers, criteria: SearchCriteria, notes: list[str]
) -> list[LoadMatch]:
    found: dict[str, LoadMatch] = {}
    for board in providers.with_capability(Port.LOADBOARD, Capability.SEARCH_LOADS):
        try:
            for match in await board.search_loads(criteria):
                found.setdefault(match.match_id, match)
        except PortError as exc:
            notes.append(f"{getattr(board, 'board_name', 'a board')} not searched: {exc}")
    return list(found.values())


async def _hours(providers: Providers, fleet: Fleet, truck: Truck) -> HoursOfService | None:
    driver = fleet.driver_of(truck)
    if driver is None or not driver.eld_driver_id:
        return None
    for eld in providers.with_capability(Port.ELD, Capability.ELD_HOS):
        try:
            hos: HoursOfService = await eld.get_hos(driver.eld_driver_id)
            return hos
        except PortError as exc:
            log.warning("hours of service of %s: %s", truck.unit_number, exc)
    return None


class _Brokers:
    """Broker checks, one lookup per MC: authority active, not out of service."""

    def __init__(self, providers: Providers) -> None:
        self.vetting = providers.with_capability(Port.VETTING, Capability.CARRIER_LOOKUP)
        self.seen: dict[str, tuple[BrokerCheck | None, str]] = {}

    async def check(self, mc: str | None) -> tuple[BrokerCheck | None, str]:
        """("ok", why) | ("unchecked", why) | (None, why it is excluded)."""
        if not mc:
            return "unchecked", "no broker MC posted: not checked"
        if mc in self.seen:
            return self.seen[mc]
        result: tuple[BrokerCheck | None, str] = ("unchecked", f"broker MC {mc} not checked")
        for provider in self.vetting:
            try:
                profile = await provider.lookup(mc_number=mc)
            except PortError as exc:
                result = ("unchecked", f"broker MC {mc} not checked: {exc}")
                continue
            if profile.authority_active is False or profile.allowed_to_operate is False:
                result = (None, f"broker MC {mc}: authority not active")
            elif profile.out_of_service:
                result = (None, f"broker MC {mc}: out of service")
            else:
                result = ("ok", f"broker MC {mc}: authority active")
            break
        self.seen[mc] = result
        return result


class _Market:
    def __init__(self, providers: Providers) -> None:
        self.rates = providers.with_capability(Port.RATES, Capability.MARKET_RATE)
        self.seen: dict[tuple[str, str, EquipmentType], float | None] = {}

    async def rpm(self, match: LoadMatch) -> float | None:
        key = (match.origin, match.destination, match.equipment)
        if key not in self.seen:
            self.seen[key] = None
            lane = Lane(origin=match.origin, destination=match.destination,
                        equipment=match.equipment)  # fmt: skip
            for provider in self.rates:
                try:
                    self.seen[key] = float((await provider.get_market_rate(lane)).rate_per_mile)
                    break
                except PortError as exc:
                    log.warning("market rate %s: %s", match.lane(), exc)
        return self.seen[key]


def _bid(
    posted: Decimal | None, market_rpm: float | None, loaded: int, min_rpm: float,
    over_max: float,
) -> tuple[Decimal, str]:  # fmt: skip
    """What to offer the broker, and why."""
    market = Decimal(str(market_rpm)) * loaded if market_rpm else None
    floor = Decimal(str(min_rpm)) * loaded
    if posted is not None:
        cap = posted * (1 + Decimal(str(over_max)))
        if market is not None and market > posted:
            bid = _money(min(market, cap))
            bid = bid - 25 if bid > cap else bid  # rounded up past the cap
            return bid, f"bid ${bid:,.0f}: posted ${posted:,.0f}, market ${market:,.0f}"
        return posted, f"bid ${posted:,.0f}: the posted rate"
    if market is not None and market >= floor:
        bid = _money(market)
        return bid, f"no rate posted: bid ${bid:,.0f} at market"
    if market is not None:
        bid = _money(floor)
        return bid, (
            f"no rate posted: bid ${bid:,.0f}, the truck's minimum (market ${market:,.0f})"
        )
    bid = _money(floor * Decimal("1.10"))
    return bid, f"no rate posted, no market rate: bid ${bid:,.0f} (the truck's minimum + 10%)"


async def make_shortlist(
    providers: Providers,
    settings: TruckDispatchSettings,
    fleet: Fleet,
    availability: Availability,
    *,
    now: datetime | None = None,
) -> Shortlist:
    """The best loads for a truck marked free, with the reasons for each."""
    now = now or utcnow()
    truck = fleet.truck(availability.truck_id)
    if truck is None:
        raise ValueError(f"truck {availability.truck_id} is not in the fleet")
    limits = _Limits(settings, truck)
    shortlist = Shortlist(
        availability_id=availability.id,
        truck_id=truck.id,
        unit_number=truck.unit_number,
        place=availability.place,
        made_at=now,
        searched=0,
    )
    here = _point(availability.place)
    parsed = split_city_state(availability.place)
    if here is None or parsed is None:
        shortlist.notes.append(f"cannot place {availability.place}")
        return shortlist
    start = max(availability.available_from, now)
    first_day = start.astimezone(_zone_of(availability.place)).date()
    criteria = SearchCriteria(
        origin_city=parsed[0],
        origin_state=parsed[1],
        equipment=truck.equipment,
        pickup_date=first_day,
        pickup_date_to=first_day + timedelta(days=settings.pickup_window_days),
        max_deadhead_miles=limits.deadhead,
    )
    matches = await _search(providers, criteria, shortlist.notes)
    shortlist.searched = len(matches)
    hos = await _hours(providers, fleet, truck)
    drive_left = hos.drive_remaining_min if hos else DRIVE_MIN
    if hos is None:
        shortlist.notes.append("hours of service unknown: a full day assumed")
    brokers, market = _Brokers(providers), _Market(providers)

    candidates: list[Candidate] = []
    for match in sorted(matches, key=lambda m: m.match_id):

        def skip(reason: str, match: LoadMatch = match) -> None:
            shortlist.excluded.append(Excluded(match_id=match.match_id, lane=match.lane(),
                                               reason=reason))  # fmt: skip

        if match.equipment is not truck.equipment:
            skip(f"needs {match.equipment.value}, the truck is {truck.equipment.value}")
            continue
        if (
            match.length_ft
            and truck.equipment_length_ft
            and (match.length_ft > truck.equipment_length_ft)
        ):
            skip(f"needs {match.length_ft} ft, the trailer is {truck.equipment_length_ft} ft")
            continue
        if match.weight_lbs and match.weight_lbs > settings.max_weight_lbs:
            skip(f"{match.weight_lbs:,} lbs is over {settings.max_weight_lbs:,}")
            continue
        if match.destination[-2:].upper() in limits.avoid:
            skip(f"delivers to {match.destination[-2:].upper()}, a state the truck avoids")
            continue
        pickup, drop = _point(match.origin), _point(match.destination)
        if pickup is None:
            skip(f"cannot place the pickup {match.origin}")
            continue
        deadhead = road_miles_estimate(here, pickup)
        if deadhead > limits.deadhead:
            skip(f"{deadhead} mi empty to the pickup, over {limits.deadhead}")
            continue
        loaded = match.miles or (road_miles_estimate(pickup, drop) if drop else None)
        if not loaded:
            skip(f"cannot place the delivery {match.destination}")
            continue
        eta = _drive(start, deadhead, drive_left)
        latest = _by_day_end(match.pickup_date, match.origin, PICKUP_BY)
        if eta > latest:
            skip(f"cannot reach the pickup on {match.pickup_date:%m/%d} "
                 f"(there {_local(eta, match.origin)})")  # fmt: skip
            continue
        load_from = max(eta, _by_day_end(match.pickup_date, match.origin, time(0)))
        rested = load_from - eta >= timedelta(minutes=BREAK_MIN)  # waited for the pickup day
        left_after = DRIVE_MIN if rested else _left_after(drive_left, deadhead)
        delivered = _drive(load_from, loaded, left_after)
        if match.delivery_date and delivered > _by_day_end(
            match.delivery_date, match.destination, time(23, 59)
        ):
            skip(f"cannot deliver by {match.delivery_date:%m/%d} "
                 f"(there {_local(delivered, match.destination)})")  # fmt: skip
            continue
        verdict, broker_why = await brokers.check(match.broker_mc)
        if verdict is None:
            skip(broker_why)
            continue
        market_rpm = await market.rpm(match)
        bid, bid_why = _bid(match.rate, market_rpm, loaded, limits.min_rpm,
                            settings.bid_over_posted_max)  # fmt: skip
        rate = match.rate if match.rate is not None else bid
        rpm = float(rate) / loaded
        if rpm < limits.min_rpm:
            skip(f"pays ${rpm:.2f}/mi, under the truck's ${limits.min_rpm:.2f} minimum")
            continue
        all_in = float(rate) / (loaded + deadhead)
        pct = rpm / market_rpm - 1 if market_rpm else None
        reasons = [
            f"${rate:,.0f} for {loaded} mi{' (estimated)' if not match.miles else ''}: "
            f"${rpm:.2f}/mi, all-in ${all_in:.2f}/mi with {deadhead} mi empty",
            f"{pct:+.0%} vs market ${market_rpm:.2f}/mi"
            if market_rpm and pct is not None
            else "no market rate",
            f"at the pickup {_local(eta, match.origin)}",
            broker_why,
            bid_why,
        ]
        candidates.append(
            Candidate(
                match_id=match.match_id,
                match=match,
                deadhead_miles=deadhead,
                loaded_miles=loaded,
                miles_estimated=not match.miles,
                rate=rate,
                bid=bid,
                rpm=round(rpm, 3),
                all_in_rpm=round(all_in, 3),
                market_rpm=market_rpm,
                market_pct=round(pct, 3) if pct is not None else None,
                pickup_eta=eta,
                broker_check=verdict,
                reasons=reasons,
            )
        )

    for c in candidates:
        c.score = _points(c, settings)
    candidates.sort(key=lambda c: (-c.score, c.match_id))
    size = settings.shortlist_size
    await _count_reloads(providers, truck, candidates[: 2 * size], settings, shortlist.notes)
    for c in candidates:
        c.score = _points(c, settings)
    candidates.sort(key=lambda c: (-c.score, c.match_id))
    shortlist.picks = candidates[:size]
    if settings.road_miles:
        await _road_deadhead(providers, availability.place, shortlist.picks)
    return shortlist


def _points(c: Candidate, settings: TruckDispatchSettings) -> float:
    points = c.all_in_rpm * 100
    if c.market_pct is not None:
        market = c.market_pct * 100 * settings.market_points
        points += max(-MARKET_POINTS_CAP, min(MARKET_POINTS_CAP, market))
    if c.reloads:
        points += min(c.reloads * settings.reload_points, settings.reload_points_max)
    return round(points, 1)


async def _count_reloads(
    providers: Providers,
    truck: Truck,
    candidates: Sequence[Candidate],
    settings: TruckDispatchSettings,
    notes: list[str],
) -> None:
    """Loads out of each delivery city around the delivery day, for the best few."""
    seen: dict[tuple[str, date], int] = {}
    for c in candidates:
        parsed = split_city_state(c.match.destination)
        if parsed is None:
            continue
        day = c.match.delivery_date or c.match.pickup_date + timedelta(
            days=1 + c.loaded_miles // 550
        )
        key = (c.match.destination, day)
        if key not in seen:
            criteria = SearchCriteria(
                origin_city=parsed[0],
                origin_state=parsed[1],
                equipment=truck.equipment,
                pickup_date=day,
                pickup_date_to=day + timedelta(days=1),
                max_deadhead_miles=RELOAD_RADIUS,
            )
            seen[key] = len(await _search(providers, criteria, notes))
        c.reloads = seen[key]
        loads = "1 load" if c.reloads == 1 else f"{c.reloads} loads"
        c.reasons.insert(2, f"{loads} out of {c.match.destination} on {day:%m/%d}")


async def _road_deadhead(providers: Providers, place: str, picks: Sequence[Candidate]) -> None:
    """Empty miles of the picks by road, where a mileage provider is configured."""
    routes = providers.with_capability(Port.MILEAGE, Capability.MILEAGE)
    if not routes:
        return
    for c in picks:
        try:
            route = await routes[0].get_route(place, c.match.origin)
        except PortError as exc:
            log.warning("road miles %s → %s: %s", place, c.match.origin, exc)
            continue
        c.deadhead_miles = route.miles
        c.all_in_rpm = round(float(c.rate) / (c.loaded_miles + route.miles), 3)
