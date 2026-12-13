"""Carriers' offers on our posted loads: which load an email is about, what it offers,
and keeping the offer on the load.

    a carrier's email → the load: an answer to mail we sent about it (In-Reply-To,
        References), else a reference of exactly one open load in the subject or body
        (our load id, its shipment id, a posting id)
    → the offer: a template first (an MC or DOT number and one dollar amount), the
        `offer_intake` model otherwise; only for an email linked to a load
    → kept on the load (`Load.offers`, once per email), the load moves to OFFERS, and
        an `offer` event wakes the load's run

A dispatcher types a phone offer in Telegram (`/offer`); it is kept the same way.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation

from pydantic import Field

from dispatch.domain import Direction, Load, LoadStatus, Offer, transition
from dispatch.extraction.schema import _Strict
from dispatch.ports.base import ConflictError
from dispatch.ports.mail import MailMessage
from dispatch.ports.storage import LoadQuery, LoadRepository
from dispatch.postings import pickup_date_passed

OPEN_FOR_OFFERS = (LoadStatus.POSTED, LoadStatus.OFFERS, LoadStatus.CARRIER_VETTED)
LOOKBACK = timedelta(days=60)

_MC = re.compile(r"\bMC\s*(?:#|No\.?|number)?\s*[:\-]?\s*(\d{4,8})\b", re.IGNORECASE)
_DOT = re.compile(r"\b(?:US\s*)?DOT\s*(?:#|No\.?|number)?\s*[:\-]?\s*(\d{5,8})\b", re.IGNORECASE)
_AMOUNT = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})+|\d{3,6})(?:\.(\d{2}))?(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# where the quoted history of a reply starts
_QUOTE_START = re.compile(r"^(On .+wrote:|-+ ?Original Message ?-+|Sent from my .+)$", re.I)
_OUTLOOK_QUOTE = re.compile(r"^From: .+", re.IGNORECASE)  # after the reply's own text


class OfferReading(_Strict):
    """What a carrier's email offers (the `offer_intake` agent's answer)."""

    is_offer: bool = Field(description="The carrier offers to haul the load for a price")
    amount_usd: float | None = Field(description="The all-in rate they ask, in USD")
    mc_number: str | None = Field(description="Their MC number, digits only")
    dot_number: str | None = Field(description="Their USDOT number, digits only")
    carrier_name: str | None = Field(description="The carrier company's name")
    contact_email: str | None = Field(description="Where to answer, if not the sender")
    contact_phone: str | None
    notes: str | None = Field(description="Their conditions in a few words, if any")


OfferReader = Callable[[str], Awaitable[OfferReading]]


def new_text(body: str) -> str:
    """The reply without its quoted history (our posting, our signature)."""
    lines: list[str] = []
    for line in body.splitlines():
        text = line.strip()
        if _QUOTE_START.match(text) or (_OUTLOOK_QUOTE.match(text) and any(lines)):
            break
        if not text.startswith(">"):
            lines.append(text)
    return "\n".join(lines)


def _ours(numbers: Iterable[str]) -> set[str]:
    return {d for n in numbers if (d := _digits(n))}


def read_by_template(text: str, *, ours: Iterable[str] = ()) -> OfferReading | None:
    """An MC or DOT number and exactly one dollar amount settle it without a model.
    `ours`: our own MC/DOT numbers, never the carrier's."""
    mine = _ours(ours)
    mcs = set(_MC.findall(text)) - mine
    dots = set(_DOT.findall(text)) - mine
    amounts = {money(whole, cents) for whole, cents in _AMOUNT.findall(text)}
    if len(amounts) != 1 or len(mcs) > 1 or len(dots) > 1 or not (mcs or dots):
        return None
    return OfferReading(
        is_offer=True,
        amount_usd=float(amounts.pop()),
        mc_number=next(iter(mcs), None),
        dot_number=next(iter(dots), None),
        carrier_name=None,
        contact_email=None,
        contact_phone=None,
        notes=None,
    )


def money(whole: str, cents: str = "") -> Decimal:
    return Decimal(whole.replace(",", "") + (f".{cents}" if cents else ""))


def offer_text(msg: MailMessage) -> str:
    """What the reader sees: the subject and the body (quoted history included: a
    short "yes, $2,100" may need the posting it answers)."""
    return (
        f"From: {msg.sender_name or ''} <{msg.sender}>\nSubject: {msg.subject}\n\n{msg.body_text}"
    )


async def read_offer(
    msg: MailMessage, llm: OfferReader, *, ours: Iterable[str] = ()
) -> tuple[OfferReading, str]:
    """(what it offers, how it was read: template | llm). The template reads only what
    the carrier wrote now; the model sees the quoted history too."""
    if found := read_by_template(f"{msg.subject}\n{new_text(msg.body_text)}", ours=ours):
        return found, "template"
    reading = await llm(offer_text(msg))
    mine = _ours(ours)
    ids = {"mc_number": reading.mc_number, "dot_number": reading.dot_number}
    theirs = {field: None if _digits(value) in mine else value for field, value in ids.items()}
    return reading.model_copy(update=theirs), "llm"


def offer_id(source: str) -> str:
    """The same email (or Telegram message) always gives the same offer id."""
    return "of_" + hashlib.sha256(source.encode()).hexdigest()[:20]


def offer_from_email(
    load: Load, msg: MailMessage, reading: OfferReading, answering: Offer | None = None
) -> Offer | None:
    """`answering`: the offer we countered, when the email answers our counter: the
    carrier is the same, whatever the reply repeats of it."""
    if not reading.is_offer or not reading.amount_usd or reading.amount_usd <= 0:
        return None
    mc, dot = _digits(reading.mc_number), _digits(reading.dot_number)
    if answering is not None and not (mc or dot):
        mc, dot = answering.mc_number, answering.dot_number
    name = (reading.carrier_name or (answering.party_name if answering else None)
            or msg.sender_name or (f"MC {mc}" if mc else msg.sender))  # fmt: skip
    return Offer(
        id=offer_id(msg.message_id),
        load_id=load.id,
        party_name=name,
        mc_number=mc,
        dot_number=dot,
        amount=Decimal(str(reading.amount_usd)),
        channel="email",
        contact_email=reading.contact_email or msg.sender,
        contact_phone=reading.contact_phone or (answering.contact_phone if answering else None),
        message_id=msg.message_id,
        notes=reading.notes,
        received_at=msg.received_at,
    )


def _digits(value: str | None) -> str | None:
    found = re.sub(r"\D", "", value or "")
    return found or None


# --- which load ------------------------------------------------------------------------


def refs_of(load: Load) -> set[str]:
    """How a carrier may name the load: our id, the shipment id, a posting id."""
    refs = {load.id, *(p.posting_id for p in load.postings)}
    if load.refs.shipment_id:
        refs.add(load.refs.shipment_id)
    return {r for r in refs if len(r) >= 4}


def _mentions(text: str, ref: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(ref)}(?![\w-])", text, re.IGNORECASE) is not None


async def open_loads(storage: LoadRepository, now: datetime | None = None) -> list[Load]:
    since = (now or datetime.now(UTC)) - LOOKBACK
    return await storage.find(
        LoadQuery(statuses=list(OPEN_FOR_OFFERS), created_after=since, limit=1000)
    )


async def load_by_ref(
    storage: LoadRepository, ref: str, statuses: Iterable[LoadStatus] = OPEN_FOR_OFFERS
) -> list[Load]:
    """Recent loads in these statuses that a dispatcher's or carrier's reference names."""
    ref = ref.strip().lstrip("#")
    since = datetime.now(UTC) - LOOKBACK
    found = await storage.find(LoadQuery(statuses=list(statuses), created_after=since, limit=1000))
    return [load for load in found if ref.lower() in {r.lower() for r in refs_of(load)}]


async def linkable(storage: LoadRepository, sender: str) -> list[Load]:
    """Loads a carrier's email may be about: our brokered loads open for offers, and
    those booked with this very sender (the signed rate confirmation coming back).
    Loads we haul ourselves (direction carrier) never take carriers' offers."""
    since = datetime.now(UTC) - LOOKBACK
    statuses = [*OPEN_FOR_OFFERS, LoadStatus.BOOKED]
    found = await storage.find(LoadQuery(statuses=statuses, created_after=since, limit=1000))
    sender = sender.lower()
    return [load for load in found if load.direction is Direction.BROKERED and (
        load.status in OPEN_FOR_OFFERS
        or (load.carrier and (load.carrier.email or "").lower() == sender))]  # fmt: skip


def mail_thread(msg: MailMessage) -> list[str]:
    """The Message-IDs an email answers, oldest first."""
    return [*msg.references, *([msg.in_reply_to] if msg.in_reply_to else [])]


async def link(storage: LoadRepository, msg: MailMessage) -> tuple[Load | None, str]:
    """(the load the email names, how it was found), or (None, why not)."""
    text = f"{msg.subject}\n{msg.body_text}"
    named = [load for load in await linkable(storage, msg.sender) if any(
        _mentions(text, ref) for ref in refs_of(load))]  # fmt: skip
    if len(named) == 1:
        return named[0], "its reference in the email"
    if named:
        names = ", ".join(sorted(ld.refs.shipment_id or ld.id for ld in named))
        return None, f"it names several open loads ({names})"
    return None, "it names none of our open loads"


# --- keeping it --------------------------------------------------------------------------


async def record(
    storage: LoadRepository, offer: Offer, now: datetime | None = None
) -> tuple[Load, bool]:
    """Keep the offer on its load: (the load, whether it is new). A posted load moves to
    OFFERS. Raises ValueError when the load takes no offers now (booked, declined, its
    pickup day is over)."""
    for _ in range(5):
        load = await storage.get(offer.load_id)
        if any(o.id == offer.id for o in load.offers):
            return load, False
        if reason := closed_for_offers(load, now or datetime.now(UTC)):
            raise ValueError(f"load {load.refs.shipment_id or load.id} {reason}")
        updated = load.model_copy(update={"offers": [*load.offers, offer]})
        if updated.status is LoadStatus.POSTED:
            updated = transition(updated, LoadStatus.OFFERS)
        try:
            return await storage.upsert(updated, expected_version=load.version), True
        except ConflictError:
            continue
    raise ConflictError(f"load {offer.load_id} kept changing; offer {offer.id} was not kept")


def closed_for_offers(load: Load, now: datetime) -> str | None:
    """Why the load takes no offers now (None: it takes them)."""
    if load.status not in OPEN_FOR_OFFERS:
        return "is " + load.status.value.replace("_", " ")
    if pickup_date_passed(load, now):
        return "is past its pickup day"
    return None


def offer_notice(load: Load, offer: Offer) -> str:
    """The dispatcher's line about a new offer (plain text)."""
    name = load.refs.shipment_id or load.id
    if offer.channel == "email":
        how = f"by email from {offer.contact_email}"
    else:
        how = f"entered by {offer.entered_by}" if offer.entered_by else offer.channel
    lines = [f"💰 Offer on load {name} ({load.lane()}): ${offer.amount:,.2f} from "
             f"{offer.carrier()}, {how}."]  # fmt: skip
    if offer.notes:
        lines.append(f"Conditions: {offer.notes}")
    price = load.pricing
    if price is not None and price.target_buy is not None and price.max_buy is not None:
        check = f"Target buy ${price.target_buy:,.0f} · max buy ${price.max_buy:,.0f}"
        if offer.amount > price.max_buy:
            check += " · ⚠️ above the max buy"
        lines.append(check)
    if not (offer.mc_number or offer.dot_number):
        lines.append("⚠️ No MC or DOT number: the carrier cannot be vetted yet.")
    return "\n".join(lines)


# --- Telegram: /offer ------------------------------------------------------------------

OFFER_USAGE = "Usage: /offer <load ref> MC123456 2100 [email]  (or DOT1234567)"


def parse_offer_command(text: str) -> tuple[str, str | None, str | None, Decimal, str | None]:
    """`/offer 30100001 MC123456 2100 dispatch@carrier.example` →
    (load ref, mc, dot, amount, email). Raises ValueError with the usage."""
    words = text.split()[1:]
    if len(words) < 3:
        raise ValueError(OFFER_USAGE)
    ref, rest = words[0], words[1:]
    mc = dot = email = None
    amount: Decimal | None = None
    for word in rest:
        if found := re.fullmatch(r"MC#?(\d{4,8})", word, re.IGNORECASE):
            mc = found.group(1)
        elif found := re.fullmatch(r"(?:US)?DOT#?(\d{5,8})", word, re.IGNORECASE):
            dot = found.group(1)
        elif _EMAIL.fullmatch(word):
            email = word.lower()
        else:
            try:
                amount = Decimal(word.lstrip("$").replace(",", ""))
            except InvalidOperation:
                raise ValueError(f"Not understood: {word}\n{OFFER_USAGE}") from None
    if amount is None or amount <= 0 or not (mc or dot):
        raise ValueError(OFFER_USAGE)
    return ref, mc, dot, amount, email
