"""A broker's rate confirmation for one of our trucks (direction carrier): which truck
hauls it, and the booking.

The truck is found by what is most certain first:
 1. the email answers our bid (its thread): that bid's truck;
 2. a client carrier's MC or DOT in the email or its attachments: that carrier's truck
    when it has one, or the one of its trucks with a bid out to this broker;
 3. bids out to this broker (the sender's domain or its MC) on loads picking up in the
    same city, the same day give or take one;
 4. a load booked by phone that waits for its rate confirmation: the same pickup city
    and day, and the same broker (its load number on the board, MC, email domain or
    name). The rate confirmation then completes that load.
When nothing matches, the load waits for a dispatcher to say which truck (or that it is
not ours).

Answers to a bid that are not a rate confirmation (a question, a counter, "covered")
go to the dispatcher who marked the truck free.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

from dispatch.domain import (
    Address,
    Availability,
    BookedCarrier,
    Direction,
    Facility,
    Load,
    LoadRefs,
    LoadStatus,
    Rates,
    Stop,
    StopType,
    TimeWindow,
    Truck,
    TruckAssignment,
    transition,
)
from dispatch.domain.timezones import tz_for_state
from dispatch.extraction.attachments import documents
from dispatch.flows.inbound import InboundServices
from dispatch.flows.tender import TenderContext
from dispatch.geo.places import split_city_state
from dispatch.infra.audit import AuditSink
from dispatch.infra.idempotency import IdempotencyStore
from dispatch.ports.fleet import Fleet
from dispatch.ports.loadboard import LoadMatch
from dispatch.ports.mail import MailMessage
from dispatch.ports.storage import LoadQuery
from dispatch.truck_dispatch import Candidate

_MC = re.compile(r"\bMC\s*(?:#|No\.?|:)?\s*-?\s*(\d{4,8})\b", re.IGNORECASE)
_DOT = re.compile(r"\b(?:US\s*)?DOT\s*(?:#|No\.?|:)?\s*-?\s*(\d{5,8})\b", re.IGNORECASE)
PHONE_LOOKBACK = timedelta(days=14)


@dataclass(frozen=True)
class TruckFound:
    truck: Truck
    how: str  # in words, for the dispatcher and the audit
    availability: Availability | None = None
    phone_load: Load | None = None  # a load booked by phone that this rate con completes


def _digits(number: str | None) -> str:
    return (number or "").lstrip("0")


def _domain(email: str | None) -> str:
    return (email or "").rpartition("@")[2].lower()


def _day(load: Load) -> date | None:
    origin = load.origin
    return origin.appointment.start.date() if origin and origin.appointment else None


def _city(place: str | None) -> tuple[str, str] | None:
    found = split_city_state(place) if place else None
    return (found[0].casefold(), found[1]) if found else None


def _origin(load: Load) -> tuple[str, str] | None:
    origin = load.origin
    if origin is None:
        return None
    a = origin.facility.address
    return a.city.casefold(), a.state


def _near_day(a: date | None, b: date | None) -> bool:
    return a is not None and b is not None and abs((a - b).days) <= 1


def _text(msg: MailMessage) -> str:
    parts = [msg.subject, msg.body_text, *(d.text or "" for d in documents(msg))]
    return "\n".join(p for p in parts if p)


async def _open(services: InboundServices, tenant: str) -> list[Availability]:
    store = services.availabilities
    return await asyncio.to_thread(store.open_availabilities, tenant)


async def _bids(services: InboundServices, tenant: str, item: Availability) -> list[dict[str, Any]]:
    store = services.availabilities
    extra = await asyncio.to_thread(store.availability_extra, tenant, item.id)
    return list(extra.get("bids") or [])


async def find_truck(
    ctx: TenderContext,
    services: InboundServices,
    fleet: Fleet,
    load: Load,
    msg: MailMessage,
    bid_for: str | None = None,
) -> TruckFound | None:
    """Our truck the rate confirmation is for, or None (a dispatcher says)."""
    tenant = ctx.config.tenant_id
    store = services.availabilities
    if bid_for:  # 1. an answer to our bid
        item = await asyncio.to_thread(store.availability, tenant, bid_for)
        truck = fleet.truck(item.truck_id) if item else None
        if item and truck:
            return TruckFound(truck, "an answer to our bid", item)
    open_now = await _open(services, tenant)
    sender = _domain(msg.sender)
    text = _text(msg)
    broker_mcs = {_digits(m) for m in _MC.findall(text)}
    day, origin = _day(load), _origin(load)

    async def bid_here(item: Availability) -> bool:
        """A bid of this truck's goes to this broker for a load picking up here."""
        for bid in await _bids(services, tenant, item):
            same_broker = _domain(bid.get("to")) == sender or (
                _digits(bid.get("broker_mc")) in broker_mcs
            )
            pickup = date.fromisoformat(bid["pickup_date"]) if bid.get("pickup_date") else None
            if same_broker and _city(bid.get("origin")) == origin and _near_day(pickup, day):
                return True
        return False

    # 2. a client carrier named by its MC or DOT
    dots = {_digits(d) for d in _DOT.findall(text)}
    named = [c for c in fleet.carriers if (_digits(c.mc_number) in broker_mcs)
             or (c.dot_number and _digits(c.dot_number) in dots)]  # fmt: skip
    for carrier in named:
        trucks = fleet.trucks_of(carrier)
        if len(trucks) == 1:
            item = next((a for a in open_now if a.truck_id == trucks[0].id), None)
            return TruckFound(trucks[0], f"MC {carrier.mc_number} on the rate confirmation", item)
        ours = [a for a in open_now if a.truck_id in {t.id for t in trucks}]
        bidding = [a for a in ours if await bid_here(a)]
        if len(bidding) == 1 and (truck := fleet.truck(bidding[0].truck_id)):
            return TruckFound(truck, f"MC {carrier.mc_number} and our bid", bidding[0])
    # 3. bids out to this broker on this pickup
    bidding = [a for a in open_now if await bid_here(a)]
    if len(bidding) == 1 and (truck := fleet.truck(bidding[0].truck_id)):
        return TruckFound(truck, "our bid to this broker on this pickup", bidding[0])
    # 4. a load booked by phone, waiting for this
    phone = await _phone_loads(ctx, load, sender, broker_mcs)
    if len(phone) == 1 and phone[0].truck and (truck := fleet.truck(phone[0].truck.truck_id)):
        return TruckFound(truck, "the load booked by phone", phone_load=phone[0])
    return None


def _company(name: str | None) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", (name or "").casefold()).split()
    return " ".join(w for w in words if w not in _COMPANY_WORDS)


_COMPANY_WORDS = frozenset({"llc", "inc", "co", "corp", "ltd", "the", "company"})


def _same_broker(phone: Load, load: Load, sender: str, mcs: set[str]) -> bool:
    extra = phone.refs.extra
    board_id = extra.get("board_id")
    return bool(
        (board_id and board_id in (load.refs.shipment_id, *load.refs.extra.values()))
        or (extra.get("broker_mc") and _digits(extra.get("broker_mc")) in mcs)
        or (extra.get("broker_email") and _domain(extra.get("broker_email")) == sender)
        or (_company(phone.customer_name) and _company(phone.customer_name)
            == _company(load.customer_name))
    )  # fmt: skip


async def _phone_loads(ctx: TenderContext, load: Load, sender: str, mcs: set[str]) -> list[Load]:
    since = load.created_at - PHONE_LOOKBACK
    query = LoadQuery(statuses=[LoadStatus.BOOKED], created_after=since, limit=500)
    found = await ctx.providers.storage.find(query)
    day, origin = _day(load), _origin(load)
    return [
        p for p in found
        if p.id != load.id and p.direction is Direction.CARRIER and p.truck is not None
        and p.source is None  # nothing came by email for it yet
        and _origin(p) == origin and _near_day(_day(p), day)
        and _same_broker(p, load, sender, mcs)
    ]  # fmt: skip


def _pay(load: Load, fallback: Decimal | None = None) -> Decimal:
    """What the load pays our truck: linehaul and fuel, as the rate confirmation says."""
    rates = load.rates
    if rates.linehaul is not None:
        return rates.linehaul + (rates.fuel_surcharge or 0)
    return fallback or Decimal(0)


async def book_truck(
    ctx: TenderContext,
    services: InboundServices,
    audit: AuditSink,
    fleet: Fleet,
    load_id: str,
    found: TruckFound,
) -> Load:
    """The load is booked for the truck: who hauls it (the client carrier, the truck and
    its driver), for what, and the dispatcher who marked the truck free. The truck's
    availability closes and its run hears of it."""
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    truck, item = found.truck, found.availability
    carrier = fleet.carrier_of(truck)
    driver = fleet.driver_of(truck)
    bid = None
    if item is not None:
        bids = await _bids(services, ctx.config.tenant_id, item)
        bid = next((Decimal(b["amount"]) for b in reversed(bids) if b.get("amount")), None)
    booked = load.model_copy(
        update={
            "carrier": BookedCarrier(
                name=carrier.name if carrier else f"truck {truck.unit_number}",
                mc_number=carrier.mc_number if carrier else None,
                dot_number=carrier.dot_number if carrier else None,
                rate=_pay(load, bid),
            ),
            "truck": TruckAssignment(
                truck_id=truck.id,
                unit_number=truck.unit_number,
                driver_id=driver.id if driver else None,
                carrier_mc=carrier.mc_number if carrier else None,
                availability_id=item.id if item else None,
            ),
            "assigned_dispatcher": (
                item.set_by if item and item.set_by else load.assigned_dispatcher
            ),
        }
    )
    if load.status is not LoadStatus.BOOKED:
        booked = transition(booked, LoadStatus.BOOKED)
    stored = await repo.upsert(booked, expected_version=load.version)
    audit.record("truck.booked", load_id=load.id, truck=truck.unit_number, how=found.how,
                 availability_id=item.id if item else None)  # fmt: skip
    if item is not None:
        await close_for(ctx, services, item.id, load.id)
    return stored


async def close_for(
    ctx: TenderContext, services: InboundServices, availability_id: str, load_id: str
) -> None:
    """A truck marked free got its load: the mark closes, its run ends."""
    tenant = ctx.config.tenant_id
    store = services.availabilities
    await asyncio.to_thread(store.close_availability, tenant, availability_id, "booked",
                            load_id=load_id)  # fmt: skip
    await asyncio.to_thread(services.events.add_event, tenant, availability_id, "booked",
                            {"load_id": load_id},
                            dedupe_key=f"booked:{availability_id}")  # fmt: skip


async def complete_phone_load(
    ctx: TenderContext, audit: AuditSink, new_id: str, phone: Load
) -> Load:
    """The rate confirmation of a load booked by phone: that load takes its stops,
    numbers and rate; the load just read from it is closed as a copy."""
    repo = ctx.providers.storage
    new = await repo.get(new_id)
    refs = new.refs.model_copy(update={"extra": {**phone.refs.extra, **new.refs.extra}})
    # the notes are the broker's now (the driver reads them), not ours about the phone call
    update: dict[str, Any] = {"refs": refs, "source": new.source, "notes": new.notes,
                              "documents": [*phone.documents, *new.documents]}  # fmt: skip
    for name in ("customer_name", "equipment", "equipment_length_ft", "commodity",
                 "weight_lbs", "stops"):  # fmt: skip
        if (value := getattr(new, name)) not in (None, [], ""):
            update[name] = value
    if new.rates.linehaul is not None:
        update["rates"] = new.rates
    current = await repo.get(phone.id)
    if current.carrier is not None:
        update["carrier"] = current.carrier.model_copy(
            update={"rate": _pay(new, current.carrier.rate)}
        )
    completed = await repo.upsert(
        current.model_copy(update=update), expected_version=current.version
    )
    closed = transition(new, LoadStatus.CANCELLED).model_copy(
        update={
            "notes": f"The rate confirmation of load {phone.id}, booked by phone.",
            "refs": new.refs.model_copy(
                update={"extra": {**new.refs.extra, "rate_con_of": phone.id}}
            ),
        }
    )
    await repo.upsert(closed, expected_version=new.version)
    audit.record("truck.rate_con", load_id=phone.id, copy=new_id)
    return completed


def _stop(seq: int, kind: StopType, place: str, day: date | None) -> Stop:
    city, state = split_city_state(place) or (place, "XX")
    zone = tz_for_state(state)
    when = None
    if day is not None and zone is not None:
        when = TimeWindow(start=datetime.combine(day, time(0), zone))
    return Stop(seq=seq, type=kind, facility=Facility(address=Address(city=city, state=state)),
                appointment=when)  # fmt: skip


def phone_load(
    tenant_id: str,
    match: LoadMatch,
    rate: Decimal,
    *,
    dispatcher: str | None,
) -> Load:
    """A load booked by phone from a shortlist pick: what the board said, until the
    broker's rate confirmation fills it in (stops are only cities so far)."""
    # the board's number is kept aside: the broker's own load number comes with the rate con
    extra = {"board": match.board, "board_id": match.external_id,
             "broker_email": match.contact_email or "",
             "broker_phone": match.contact_phone or match.contact or "",
             "broker_mc": match.broker_mc or ""}  # fmt: skip
    refs = LoadRefs(extra={k: v for k, v in extra.items() if v})
    load = Load(
        tenant_id=tenant_id,
        direction=Direction.CARRIER,
        customer_name=match.broker_name,
        refs=refs,
        equipment=match.equipment,
        equipment_length_ft=match.length_ft,
        weight_lbs=match.weight_lbs,
        stops=[
            _stop(1, StopType.PICKUP, match.origin, match.pickup_date),
            _stop(2, StopType.DELIVERY, match.destination, match.delivery_date),
        ],
        rates=Rates(linehaul=rate),
        assigned_dispatcher=dispatcher,
        notes="Booked by phone from the board; the broker's rate confirmation completes it.",
    )
    return transition(load, LoadStatus.PARSED)


def phone_found(c: Candidate, truck: Truck, item: Availability | None) -> TruckFound:
    return TruckFound(truck, f"booked by phone (#{c.match.external_id})", item)


def awaits_rate_con(load: Load) -> bool:
    """A load booked by phone whose rate confirmation has not come: its stops are only
    the board's cities, so the driver's instructions wait for it."""
    return load.direction is Direction.CARRIER and load.source is None


async def fleet_of(ctx: TenderContext) -> Fleet:
    source = ctx.providers.fleet
    return await source.fleet() if source else Fleet()


# --- in the inbound run ----------------------------------------------------------------


def for_trucks(load: Load, document_type: str | None, fleet: Fleet) -> bool:
    """A broker's rate confirmation, and trucks of ours it may be for."""
    return (document_type == "rate_confirmation" and load.direction is Direction.CARRIER
            and bool(fleet.trucks))  # fmt: skip


async def take(
    ctx: TenderContext,
    services: InboundServices,
    audit: AuditSink,
    fleet: Fleet,
    msg: MailMessage,
    load_id: str,
    bid_for: str | None = None,
) -> dict[str, Any]:
    """A rate confirmation just read into a load: the truck it books, or none found (the
    load's run asks a dispatcher). Returns the inbound run's values (`load_id` changes
    to the load booked by phone it completes). Safe to run again after a crash."""
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    if of := load.refs.extra.get("rate_con_of"):  # completed a load booked by phone
        done = await repo.get(of)
        unit = done.truck.unit_number if done.truck else None
        return {"load_id": of, "truck": unit, "truck_how": "the load booked by phone"}
    if load.truck is not None:
        return {"truck": load.truck.unit_number}
    found = await find_truck(ctx, services, fleet, load, msg, bid_for)
    if found is None:
        audit.record("truck.unmatched", load_id=load.id, bid_for=bid_for)
        return {"truck": None, "truck_how": None}
    if found.phone_load is not None:
        done = await complete_phone_load(ctx, audit, load.id, found.phone_load)
        await asyncio.to_thread(services.events.add_event, ctx.config.tenant_id, done.id,
                                "rate_con", {"copy": load.id},
                                dedupe_key=f"rate_con:{load.id}")  # fmt: skip
        return {"load_id": done.id, "truck": found.truck.unit_number, "truck_how": found.how}
    await book_truck(ctx, services, audit, fleet, load.id, found)
    return {"truck": found.truck.unit_number, "truck_how": found.how}


_QUOTED = re.compile(r"^\s*(>|On .+ wrote:|-{2,}\s*Original Message|From:\s)", re.IGNORECASE)


def reply_text(body: str, limit: int = 400) -> str:
    """What an answer says, without the mail it quotes."""
    lines = []
    for line in body.splitlines():
        if _QUOTED.match(line):
            break
        lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


async def bid_reply(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    availability_id: str,
    purpose: str,
    reason: str | None,
) -> None:
    """A broker answered our bid with something other than a rate confirmation (a
    question, a counter, "covered"): the dispatcher who marked the truck free hears it."""
    tenant = ctx.config.tenant_id
    key = f"{tenant}:bid_reply:{msg.message_id}"
    if idempotency.get(key):
        return
    store = services.availabilities
    item = await asyncio.to_thread(store.availability, tenant, availability_id)
    match_id = purpose.partition(":")[2]
    bids = await _bids(services, tenant, item) if item else []
    bid = next((b for b in bids if b.get("match_id") == match_id), None)
    unit = item.unit_number if item else "?"
    about = f"our bid for truck {unit}"
    if bid:
        amount = f", ${Decimal(bid['amount']):,.0f}" if bid.get("amount") else ""
        about = (f"our bid #{bid.get('n')} for truck {unit} "
                 f"({bid.get('origin')} → {bid.get('destination')}{amount})")  # fmt: skip
    now = "" if item is None or item.status == "open" else f" (the truck is {item.status} now)"
    said = reply_text(msg.body_text or "")
    lines = [f"📨 {msg.sender} answered {about}{now}: {msg.subject}", said, reason or ""]
    await services.notifier.notice("\n".join(p for p in lines if p), None,
                                   to=item.set_by if item else None)  # fmt: skip
    idempotency.put(key, "sent")
