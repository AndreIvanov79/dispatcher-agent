"""Trucks marked free by a dispatcher: `/free 101 [Savannah, GA] [12/15 [08:00]]`
(without a place, the truck's ELD says where it is)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from dispatch.domain import Availability
from dispatch.domain.models import AvailabilityStatus, utcnow
from dispatch.domain.timezones import tz_for_state
from dispatch.geo.places import locate, split_city_state
from dispatch.ports.base import NotFoundError

FREE_USAGE = (
    "Usage: /free <unit> [City, ST] [MM/DD [HH:MM]], e.g. /free 101 Savannah, GA 12/15 08:00 "
    "(no place: where its ELD shows it)"
)
_DATE = re.compile(r"\d{1,2}/\d{1,2}")
_TIME = re.compile(r"\d{1,2}:\d{2}")


@dataclass(frozen=True)
class FreeRequest:
    unit: str
    place: str | None  # "Savannah, GA"; None: ask the truck's ELD
    available_from: datetime | None  # None until the place is known (its local time)
    day: str | None = None  # as typed: "12/15"
    clock: str | None = None  # as typed: "08:00"

    def at(self, place: str, now: datetime) -> FreeRequest:
        """The request with its place known, and so the time."""
        when = free_from(place, self.day, self.clock, now)
        return FreeRequest(self.unit, place, when, self.day, self.clock)


def parse_free(text: str, now: datetime) -> FreeRequest:
    """What `/free` says; ValueError with what to fix. The time is the place's local
    time; no date means now, a date without a time its start."""
    words = text.split()
    if len(words) < 2:
        raise ValueError(FREE_USAGE)
    unit, rest = words[1].lstrip("#"), words[2:]
    clock = rest.pop() if rest and _TIME.fullmatch(rest[-1]) else None
    day = rest.pop() if rest and _DATE.fullmatch(rest[-1]) else None
    if clock and not day:
        raise ValueError("Give the date with the time, e.g. 12/15 08:00.")
    typed = " ".join(rest)
    if not typed:
        free_from("Washington, DC", day, clock, now)  # only to check the date
        return FreeRequest(unit, None, None, day, clock)
    parsed = split_city_state(typed)
    if parsed is None:
        raise ValueError(f"Where is “{typed}”? Write it as City, ST. {FREE_USAGE}")
    city, state = parsed
    city = city.title() if city.islower() else city
    try:
        locate(f"{city}, {state}")
    except NotFoundError:
        raise ValueError(f"I don't know {city}, {state}: check the spelling.") from None
    return FreeRequest(unit, None, None, day, clock).at(f"{city}, {state}", now)


def free_from(place: str, day: str | None, clock: str | None, now: datetime) -> datetime:
    """From when a truck is free: `day` and `clock` in the place's local time."""
    if day is None:
        return now
    parsed = split_city_state(place)
    zone = tz_for_state(parsed[1] if parsed else None) or UTC
    month, mday = (int(n) for n in day.split("/"))
    hour, minute = (int(n) for n in clock.split(":")) if clock else (0, 0)
    local_now = now.astimezone(zone)
    try:
        when = datetime(local_now.year, month, mday, hour, minute, tzinfo=zone)
    except ValueError:
        raise ValueError(f"No such date or time: {day} {clock or ''}".strip()) from None
    if when < local_now - timedelta(days=180):  # December's /free for January
        when = when.replace(year=when.year + 1)
    return max(when, now)


def when_local(item: Availability, now: datetime) -> str:
    """ "now" or "12/15 08:00 EST", in the time of the place the truck is free at."""
    if item.available_from <= now + timedelta(minutes=5):
        return "now"
    parsed = split_city_state(item.place)
    zone = tz_for_state(parsed[1] if parsed else None) or UTC
    return f"{item.available_from.astimezone(zone):%m/%d %H:%M %Z}"


class Availabilities(Protocol):
    """Where trucks marked free are kept (the technical database)."""

    def open_availability(self, item: Availability) -> Availability | None: ...

    def availability(self, tenant_id: str, availability_id: str) -> Availability | None: ...

    def open_availabilities(self, tenant_id: str) -> list[Availability]: ...

    def close_availability(
        self,
        tenant_id: str,
        availability_id: str,
        status: AvailabilityStatus,
        *,
        load_id: str | None = None,
    ) -> Availability | None: ...

    def availability_extra(self, tenant_id: str, availability_id: str) -> dict[str, Any]: ...

    def set_availability_extra(
        self, tenant_id: str, availability_id: str, extra: dict[str, Any]
    ) -> None: ...


@dataclass
class MemoryAvailabilities:
    """In-process stand-in for the technical database (offline runs, tests)."""

    items: dict[str, Availability] = field(default_factory=dict)
    extras: dict[str, dict[str, Any]] = field(default_factory=dict)

    def open_availability(self, item: Availability) -> Availability | None:
        replaced = next((a for a in self.items.values() if a.tenant_id == item.tenant_id
                         and a.truck_id == item.truck_id and a.status == "open"), None)  # fmt: skip
        if replaced is not None:
            replaced = self.close_availability(item.tenant_id, replaced.id, "cancelled")
        self.items[item.id] = item
        return replaced

    def availability(self, tenant_id: str, availability_id: str) -> Availability | None:
        found = self.items.get(availability_id)
        return found if found and found.tenant_id == tenant_id else None

    def open_availabilities(self, tenant_id: str) -> list[Availability]:
        return [a for a in self.items.values() if a.tenant_id == tenant_id and a.status == "open"]

    def close_availability(
        self,
        tenant_id: str,
        availability_id: str,
        status: AvailabilityStatus,
        *,
        load_id: str | None = None,
    ) -> Availability | None:
        found = self.availability(tenant_id, availability_id)
        if found is None or found.status != "open":
            return None
        closed = found.model_copy(update={"status": status, "closed_at": utcnow(),
                                          "load_id": load_id})  # fmt: skip
        self.items[availability_id] = closed
        return closed

    def availability_extra(self, tenant_id: str, availability_id: str) -> dict[str, Any]:
        return dict(self.extras.get(availability_id, {}))

    def set_availability_extra(
        self, tenant_id: str, availability_id: str, extra: dict[str, Any]
    ) -> None:
        self.extras[availability_id] = dict(extra)
