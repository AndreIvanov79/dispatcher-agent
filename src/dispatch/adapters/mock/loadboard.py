from __future__ import annotations

import os
import zlib
from datetime import date, timedelta
from decimal import ROUND_CEILING, Decimal
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import EquipmentType, LoadPosting
from dispatch.geo import LatLon, haversine_miles, locate, road_miles_estimate
from dispatch.ports.base import Capability, NotFoundError, Port
from dispatch.ports.loadboard import LoadMatch, PostingRequest, SearchCriteria, TruckMatch
from dispatch.registry import register

BASE_RPM = {
    EquipmentType.VAN: Decimal("2.40"),
    EquipmentType.REEFER: Decimal("2.85"),
    EquipmentType.FLATBED: Decimal("2.75"),
}
# Real freight cities; the loads between them are made up.
HUB_NAMES = (
    "Atlanta, GA",
    "Savannah, GA",
    "Macon, GA",
    "Augusta, GA",
    "Valdosta, GA",
    "Brunswick, GA",
    "Columbus, GA",
    "Jacksonville, FL",
    "Orlando, FL",
    "Tampa, FL",
    "Miami, FL",
    "Charlotte, NC",
    "Raleigh, NC",
    "Greensboro, NC",
    "Columbia, SC",
    "Charleston, SC",
    "Greenville, SC",
    "Florence, SC",
    "Birmingham, AL",
    "Montgomery, AL",
    "Mobile, AL",
    "Dothan, AL",
    "Nashville, TN",
    "Memphis, TN",
    "Knoxville, TN",
    "Chattanooga, TN",
    "Louisville, KY",
    "Lexington, KY",
    "Indianapolis, IN",
    "Columbus, OH",
    "Cincinnati, OH",
    "Cleveland, OH",
    "Detroit, MI",
    "Chicago, IL",
    "St. Louis, MO",
    "Kansas City, MO",
    "Dallas, TX",
    "Houston, TX",
    "San Antonio, TX",
    "Laredo, TX",
    "Oklahoma City, OK",
    "Little Rock, AR",
    "Jackson, MS",
    "New Orleans, LA",
    "Richmond, VA",
    "Norfolk, VA",
    "Harrisburg, PA",
    "Allentown, PA",
    "Baltimore, MD",
    "Newark, NJ",
    "Albany, NY",
    "Boston, MA",
    "Phoenix, AZ",
    "Denver, CO",
    "Los Angeles, CA",
)
HUBS: dict[str, LatLon] = {name: locate(name) for name in HUB_NAMES}
# Made-up brokers. The mock vetting fails MC numbers ending in 0: that one is a broker
# whose authority is not active.
BROKERS = (
    ("Quillstone Logistics", "614402", "quillstone-logistics.example"),
    ("Fernhollow Freight", "623517", "fernhollow-freight.example"),
    ("Tallowbrook Brokerage", "638224", "tallowbrook.example"),
    ("Harrowgate Freight", "645093", "harrowgate-freight.example"),
    ("Brindlewood Transport", "652786", "brindlewood.example"),
    ("Copperfen Logistics", "667349", "copperfen.example"),
    ("Wrenfield Freight", "671455", "wrenfield.example"),
    ("Mossbank Logistics", "689930", "mossbank-logistics.example"),
)


def _broker_email(name: str | None) -> str | None:
    """The address in the .env variable `name`, never echoed (it is someone's mailbox)."""
    if name is None:
        return None
    value = os.environ.get(name, "").strip()
    if "@" not in value:
        raise ValueError(f"loadboard mock: broker_email_env {name} in .env holds no address")
    return value


def _hash(*parts: object) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def _round25(amount: Decimal) -> Decimal:
    return (amount / 25).to_integral_value(rounding=ROUND_CEILING) * 25


def _point(place: str) -> LatLon | None:
    try:
        return locate(place)
    except NotFoundError:
        return None


def _fits(match: LoadMatch, criteria: SearchCriteria) -> bool:
    """What a board's search filters on: equipment, pickup days, the radius, lanes."""
    last = criteria.pickup_date_to or criteria.pickup_date
    if match.equipment is not criteria.equipment:
        return False
    if not criteria.pickup_date <= match.pickup_date <= last:
        return False
    if criteria.destination_states and match.destination[-2:] not in criteria.destination_states:
        return False
    if criteria.origin_city:
        here = _point(f"{criteria.origin_city}, {criteria.origin_state}")
        there = _point(match.origin)
        if here and there and haversine_miles(here, there) > criteria.max_deadhead_miles:
            return False
    return True


@register(Port.LOADBOARD, "mock")
class MockLoadBoard(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.POST_LOAD,
            Capability.UPDATE_POSTING,
            Capability.REMOVE_POSTING,
            Capability.SEARCH_LOADS,
            Capability.SEARCH_TRUCKS,
        }
    )

    def __init__(
        self,
        board_name: str = "mockboard",
        matches: list[dict[str, Any]] | None = None,
        broker_email_env: str | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.board_name = board_name
        # A trial run: every load's broker email is the address in this .env variable (a
        # mailbox of yours), so a bid reaches you and not a made-up broker's .example domain.
        self.broker_email = _broker_email(broker_email_env)
        self.postings: dict[str, LoadPosting] = {}
        # Loads to find instead of made-up ones (tests, evals): LoadMatch fields.
        self.seeded = (
            None
            if matches is None
            else [LoadMatch.model_validate({"board": board_name, **m}) for m in matches]
        )

    async def post_load(self, request: PostingRequest) -> LoadPosting:
        self._record("post_load", request=request.model_dump(mode="json"))
        posting = LoadPosting(
            load_id=request.load_id,
            board=self.board_name,
            posting_id=f"{self.board_name}-{len(self.postings) + 1:05d}",
            rate=request.rate,
        )
        self.postings[posting.posting_id] = posting
        return posting

    async def update_posting(self, posting_id: str, rate: Decimal) -> LoadPosting:
        self._record("update_posting", posting_id=posting_id, rate=str(rate))
        posting = self.postings.get(posting_id)
        if posting is None or posting.status != "active":
            raise NotFoundError(f"posting {posting_id} is not live on {self.board_name}")
        self.postings[posting_id] = posting.model_copy(update={"rate": rate})
        return self.postings[posting_id]

    async def remove_posting(self, posting_id: str) -> None:
        self._record("remove_posting", posting_id=posting_id)
        if posting_id not in self.postings or self.postings[posting_id].status != "active":
            raise NotFoundError(f"posting {posting_id} is not live on {self.board_name}")
        self.postings[posting_id] = self.postings[posting_id].model_copy(
            update={"status": "removed"}
        )

    async def search_loads(self, criteria: SearchCriteria) -> list[LoadMatch]:
        """Seeded loads (option `matches`) when given, else made-up loads between real
        freight cities around the origin: stable for the same search. With
        `broker_email_env` their broker email is that address."""
        self._record("search_loads", criteria=criteria.model_dump(mode="json"))
        found = self.seeded if self.seeded is not None else self._made_up(criteria)
        fits = [m for m in found if _fits(m, criteria)]
        if self.broker_email:
            return [m.model_copy(update={"contact_email": self.broker_email}) for m in fits]
        return fits

    def _made_up(self, criteria: SearchCriteria) -> list[LoadMatch]:
        origin = _point(f"{criteria.origin_city}, {criteria.origin_state}")
        if origin is None:
            return []
        near = [h for h in HUBS if haversine_miles(origin, HUBS[h]) <= criteria.max_deadhead_miles]
        days = (criteria.pickup_date_to or criteria.pickup_date) - criteria.pickup_date
        found = []
        for hub in near or [f"{criteria.origin_city}, {criteria.origin_state}"]:
            start = HUBS.get(hub) or origin
            for n in range(2 + _hash(hub, criteria.pickup_date) % 3):
                key = f"{hub}|{criteria.pickup_date}|{criteria.equipment}|{n}"
                far = [d for d in HUBS if haversine_miles(start, HUBS[d]) > 150]
                if criteria.destination_states:
                    far = [d for d in far if d[-2:] in criteria.destination_states]
                if not far:
                    continue
                dest = far[_hash(key, "dest") % len(far)]
                miles = road_miles_estimate(start, HUBS[dest])
                pickup = criteria.pickup_date + timedelta(days=_hash(key, "day") % (days.days + 1))
                rpm = BASE_RPM.get(criteria.equipment, Decimal("2.50"))
                rpm *= Decimal(82 + _hash(key, "rate") % 44) / 100  # 0.82 - 1.25 of market
                rate = None if _hash(key, "call") % 6 == 0 else _round25(rpm * miles)
                name, mc, domain = BROKERS[_hash(key, "broker") % len(BROKERS)]
                phone = f"(555) 013-{1000 + _hash(key, 'phone') % 9000}"
                found.append(
                    LoadMatch(
                        board=self.board_name,
                        external_id=f"L{_hash(key, 'id') % 10**6:06d}",
                        origin=hub,
                        destination=dest,
                        pickup_date=pickup,
                        delivery_date=pickup + timedelta(days=1 + miles // 550),
                        equipment=criteria.equipment,
                        length_ft=48 if criteria.equipment is EquipmentType.FLATBED else 53,
                        weight_lbs=20000 + 1000 * (_hash(key, "lbs") % 25),
                        rate=rate,
                        miles=miles,
                        broker_name=name,
                        broker_mc=mc,
                        contact=f"{name} {phone}",
                        contact_email=f"loads@{domain}",
                        contact_phone=phone,
                    )
                )
        return found

    async def search_trucks(self, criteria: SearchCriteria) -> list[TruckMatch]:
        self._record("search_trucks", criteria=criteria.model_dump(mode="json"))
        return [
            TruckMatch(
                board=self.board_name,
                external_id=f"{self.board_name}-T{i}",
                carrier_name=f"Mock Carrier {i}",
                mc_number=f"MC{700100 + i}",
                origin=f"{criteria.origin_city or 'Springfield'}, {criteria.origin_state}",
                equipment=criteria.equipment,
                available_date=criteria.pickup_date or date.today(),
            )
            for i in (1, 2)
        ]
