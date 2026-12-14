"""Telling people: a card for every new load, a card with buttons for every approval.

The flows and the worker talk to a `Notifier`; Telegram is the first implementation.
Cards go to the load's dispatcher (their private chat with the bot), or to the group
chat when the dispatcher has no Telegram id. New-load cards also go to the group.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, Protocol

from dispatch.adapters.messaging.telegram import Button, TelegramBot, escape
from dispatch.adapters.storage.sheets_layout import EQUIPMENT_NAMES
from dispatch.config import TenantConfig
from dispatch.domain import Driver, Load, Offer
from dispatch.domain.models import EQUIPMENT_LABELS
from dispatch.driver_messages import broker_email
from dispatch.flows.base import ApprovalRequest
from dispatch.infra.system_db import SystemDB
from dispatch.ports.base import Port, PortError
from dispatch.ports.documents import RenderedDocument
from dispatch.tools.replies import accept_text, counter_text, decline_text
from dispatch.truck_dispatch import Candidate, Shortlist

log = logging.getLogger(__name__)

CATEGORY_TITLES = {
    "load_tender": "New load tender",
    "load_offer": "New load offer",
    "rate_confirmation": "Rate confirmation",
    "updated": "Load updated",
}
DECISION_LABELS = {"approve": "✅ Approve", "reject": "❌ Reject"}
DECIDED = {"approve": "✅ Approved", "reject": "❌ Rejected", "edit": "✏️ Edited"}


class Notifier(Protocol):
    """`to`: a dispatcher by name (a truck's cards go to whoever marked it free);
    otherwise the load's dispatcher, or the group."""

    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None: ...

    async def approval(
        self,
        thread_id: str,
        approval: ApprovalRequest,
        load: Load | None,
        *,
        to: str | None = None,
    ) -> bool:
        """Send the card once; calling again for the same approval does nothing.
        Returns whether a card was sent now."""
        ...

    async def notice(
        self, text: str, load: Load | None = None, *, to: str | None = None
    ) -> None: ...

    async def card(
        self, text: str, buttons: list[list[Button]], *, to: str | None = None
    ) -> str | None:
        """A message (HTML `text`) with buttons; returns where it went ("chat:message")."""
        ...

    async def deadline(self, load: Load, text: str, *, decide_again: bool) -> None:
        """A tender deadline reminder (HTML `text`), with a “Decide again” button when
        the load's run waits for one."""
        ...

    async def driver(self, driver: Driver, text: str) -> str:
        """A message (plain `text`) to a driver of ours, in their own chat with the bot.
        Returns the message's id. Raises `PortError` when it cannot be delivered: no
        Telegram id, or the driver never wrote to the bot."""
        ...


@dataclass
class RecordingNotifier:
    """Keeps what would have been sent (offline runs, tests)."""

    sent: list[tuple[str, Any]] = field(default_factory=list)

    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None:
        self.sent.append(("new_load", {"load_id": load.id, "category": category,
                                       "sheet": sheet.filename if sheet else None}))  # fmt: skip
        log.info("new %s %s (%s)", category, load.refs.shipment_id or load.id, load.lane())

    async def approval(
        self,
        thread_id: str,
        approval: ApprovalRequest,
        load: Load | None,
        *,
        to: str | None = None,
    ) -> bool:
        if any(kind == "approval" and data["id"] == approval.id for kind, data in self.sent):
            return False
        self.sent.append(("approval", {"id": approval.id, "action": approval.action,
                                       "thread_id": thread_id, "to": to}))  # fmt: skip
        return True

    async def notice(self, text: str, load: Load | None = None, *, to: str | None = None) -> None:
        self.sent.append(("notice", text))
        log.info("notice: %s", text)

    async def card(
        self, text: str, buttons: list[list[Button]], *, to: str | None = None
    ) -> str | None:
        self.sent.append(("card", {"text": text, "buttons": buttons, "to": to}))
        return f"recorded:{len(self.sent)}"

    async def deadline(self, load: Load, text: str, *, decide_again: bool) -> None:
        self.sent.append(("deadline", {"load_id": load.id, "text": text,
                                       "decide_again": decide_again}))  # fmt: skip
        log.info("deadline: %s", text)

    async def driver(self, driver: Driver, text: str) -> str:
        if not driver.telegram_chat_id:
            raise PortError(f"{driver.name} has no Telegram id")
        self.sent.append(("driver", {"driver": driver.name, "text": text}))
        return str(len(self.sent))


# --- card text (Telegram HTML) -------------------------------------------------------


def _when(dt: datetime | None) -> str:
    return f"{dt:%a %m/%d %H:%M}" if dt else "?"


def _money(value: Decimal | float) -> str:
    return f"${value:,.2f}"


def _goods(load: Load) -> list[str]:
    """Equipment and commodity, without saying the same thing twice ('DRY' on a dry van)."""
    equipment = load.equipment
    facts = [EQUIPMENT_LABELS[equipment] if equipment else None]
    same = (
        {EQUIPMENT_NAMES[equipment].lower(), EQUIPMENT_LABELS[equipment].lower()}
        if equipment
        else set()
    )
    if load.commodity and load.commodity.strip().lower() not in same:
        facts.append(load.commodity)
    return [f for f in facts if f]


def load_card(load: Load, category: str) -> str:
    title = CATEGORY_TITLES.get(category, "New load")
    lines = [f"🚚 <b>{escape(title)}</b> · {escape(load.refs.shipment_id or load.id)}"]
    if load.customer_name:
        lines.append(escape(load.customer_name))
    lines.append(f"<b>{escape(load.lane())}</b>")
    o, d = load.origin, load.destination
    pickup = _when(o.appointment.start if o and o.appointment else None)
    delivery = _when(d.appointment.start if d and d.appointment else None)
    lines.append(f"Pickup {pickup} · Delivery {delivery}")
    facts = _goods(load)
    if load.weight_lbs is not None:
        facts.insert(1, f"{load.weight_lbs:,} lbs")
    rate = load.rates.sell_rate or load.rates.linehaul
    if rate is not None:
        facts.append(_money(rate))
    if facts:
        lines.append(escape(" · ".join(facts)))
    if load.response_required_by:
        lines.append(f"⏰ Respond by {escape(_when(load.response_required_by))}")
    if load.truck is not None:
        hauler = f" · {load.carrier.name}" if load.carrier else ""
        lines.append(escape(f"🚛 Truck {load.truck.unit_number}{hauler}"))
    if load.assigned_dispatcher:
        lines.append(f"👤 {escape(load.assigned_dispatcher)}")
    if load.low_confidence_fields:
        lines.append("⚠️ Check: " + escape(", ".join(load.low_confidence_fields)))
    return "\n".join(lines)


# Approval cards ask one plain question: what happens when the person presses Approve.
# A builder returns (title, HTML lines), or None when it lacks what it needs (no load):
# then the generic card lists the arguments in words.
Card = tuple[str, list[str]]
CardBuilder = Callable[[dict[str, Any], Load | None, Sequence[str]], Card | None]


def _trip(load: Load) -> str:
    origin = load.origin
    pickup = origin.appointment.start if origin and origin.appointment else None
    goods = " · ".join(_goods(load))
    text = load.lane() + (f" · pickup {_when(pickup)}" if pickup else "")
    return escape(text + (f" · {goods}" if goods else ""))


def _tender_pays(load: Load) -> Decimal | None:
    return load.rates.sell_rate or load.rates.linehaul


def _shipper_gets(load: Load, text: str) -> list[str]:
    source = load.source
    if source and source.channel == "edi":
        return ["📨 Approve sends an EDI 990 to the shipper."]
    if source and source.sender:
        return [f"✉️ Approve emails {escape(source.sender)}:", f"<i>{escape(text)}</i>"]
    return ["No reply goes out: tell the shipper yourself."]


PRICE_DECISIONS = {"accept": "accept", "decline": "decline", "review": "needs a look"}


def price_lines(load: Load) -> list[str]:
    """The price check in words (HTML): miles and $/mile, the expected carrier cost
    against the market, the margin, the target and max buy, the recommendation."""
    price = load.pricing
    if price is None:
        return []
    head = [f"Tender pays {_money(price.sell_rate)}"] if price.sell_rate is not None else []
    if price.miles is not None:
        estimated = " (straight-line estimate)" if price.miles.estimated else ""
        head.append(f"{price.miles.miles:,} mi{estimated}")
        if (per_mile := price.per_mile(price.sell_rate)) is not None:
            head.append(f"${per_mile}/mi")
    cost = []
    if price.expected_cost is not None:
        market = price.market
        seen = f" (market {_money(market.low)}–{_money(market.high)})" if market else ""
        cost.append(f"Carrier ≈ {_money(price.expected_cost)}{seen}")
    if price.margin is not None:
        cost.append(f"margin ≈ {_money(price.margin)} ({price.margin_pct}%)")
    lines = [" · ".join(head), " · ".join(cost)]
    if price.target_buy is not None and price.max_buy is not None:
        lines.append(f"Target buy {_money(price.target_buy)} · max buy {_money(price.max_buy)}")
    advice = f"💡 Price check: {PRICE_DECISIONS[price.decision]}"
    lines.append(advice + (": " + "; ".join(price.reasons) if price.reasons else ""))
    return [escape(line) for line in lines if line]


def _money_lines(load: Load) -> list[str]:
    """The price check, or for a load priced before there was one, its rates."""
    if load.pricing is not None:
        return price_lines(load)
    pays, carrier = _tender_pays(load), load.rates.buy_rate
    money = [f"Tender pays {_money(pays)}"] if pays is not None else []
    if carrier is not None:
        money.append(f"market carrier rate {_money(carrier)}")
        if pays is not None:
            money.append(f"margin ≈ {_money(pays - carrier)}")
    return [escape(" · ".join(money))] if money else []


def _accept_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load), *_money_lines(load)]
    lines += _shipper_gets(load, accept_text(load, args.get("note")))
    return f"Accept tender {load.refs.shipment_id or load.id}?", lines


def _decline_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load), *_money_lines(load)]
    lines += _shipper_gets(load, decline_text(load, str(args.get("reason") or "")))
    return f"Decline tender {load.refs.shipment_id or load.id}?", lines


def _post_card(args: dict[str, Any], load: Load | None, boards: Sequence[str]) -> Card | None:
    if load is None:
        return None
    where = f"load boards ({', '.join(boards)})" if boards else "load boards"
    lines = [_trip(load), *_offer_money(load, _rate_arg(args))]
    if comments := args.get("comments"):
        lines.append(f"For carriers: <i>{escape(str(comments))}</i>")
    return f"Post load {load.refs.shipment_id or load.id} to {where}?", lines


def _offer_money(
    load: Load, offered: Decimal | None, label: str = "Carriers are offered"
) -> list[str]:
    """What carriers would be offered against what the tender pays and the price check."""
    lines = []
    money = [f"{label} {_money(offered)}"] if offered is not None else []
    if (pays := _tender_pays(load)) is not None:
        money.append(f"tender pays {_money(pays)}")
        if offered is not None:
            money.append(f"margin {_money(pays - offered)}")
    if money:
        lines.append(escape(" · ".join(money)))
    price = load.pricing
    if price is not None and price.target_buy is not None and price.max_buy is not None:
        check = f"Price check: target {_money(price.target_buy)} · max buy {_money(price.max_buy)}"
        lines.append(escape(check))
        if offered is not None and offered > price.max_buy:
            lines.append("⚠️ The offer is above the max buy.")
    return lines


def _rate_arg(args: dict[str, Any]) -> Decimal | None:
    try:
        return Decimal(str(args.get("rate")))
    except ArithmeticError:
        return None


def _live_postings(load: Load) -> list[str]:
    return [f"{p.board} {p.posting_id}" + (f" at {_money(p.rate)}" if p.rate is not None else "")
            for p in load.postings if p.status == "active"]  # fmt: skip


def _update_posting_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load)]
    if live := _live_postings(load):
        lines.append(escape("Live now: " + ", ".join(live)))
    lines += _offer_money(load, _rate_arg(args))
    name = load.refs.shipment_id or load.id
    rate = _rate_arg(args)
    to = f" to {_money(rate)}" if rate is not None else ""
    return f"Change the posted rate of load {name}{to}?", lines


def _remove_postings_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load)]
    if live := _live_postings(load):
        lines.append(escape("Comes down: " + ", ".join(live)))
    return f"Take load {load.refs.shipment_id or load.id} off the load boards?", lines


def _message_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    channel, address = args.get("channel") or "chat", args.get("address") or "?"
    lines = [_trip(load)] if load else []
    lines.append(f"<i>{escape(str(args.get('text') or ''))}</i>")
    return f"Send a {channel} message to {address}?", lines


def _generic_card(action: str, args: dict[str, Any], load: Load | None) -> Card:
    lines = [_trip(load)] if load else []
    for name, value in args.items():
        if name != "load_id" and value not in (None, ""):
            lines.append(f"{escape(name.replace('_', ' '))}: {escape(str(value)[:300])}")
    subject = f" for {load.refs.shipment_id or load.id}" if load else ""
    return f"Allow {action.replace('_', ' ')}{subject}?", lines


def _offer_of(args: dict[str, Any], load: Load | None) -> Offer | None:
    if load is None:
        return None
    return next((o for o in load.offers if o.id == args.get("offer_id")), None)


VETTING_MARKS = {"pass": "✅", "warn": "⚠️", "fail": "⛔"}


def vetting_line(offer: Offer) -> str:
    report = offer.vetting
    if report is None:
        return "⚠️ Not vetted yet"
    verdict = report.verdict.value
    reasons = f": {'; '.join(report.reasons)}" if report.reasons else ""
    return escape(f"{VETTING_MARKS[verdict]} Vetting ({report.provider}): {verdict}{reasons}")


def _their_offer(offer: Offer) -> str:
    how = f"by email from {offer.contact_email}" if offer.channel == "email" else offer.channel
    if offer.entered_by:
        how = f"entered by {offer.entered_by}"
    return escape(f"Their offer {_money(offer.amount)} from {offer.carrier()}, {how}")


def _counter_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    offer = _offer_of(args, load)
    if load is None or offer is None:
        return None
    try:
        amount = Decimal(str(args.get("amount"))).quantize(Decimal("0.01"))
    except ArithmeticError:
        return None
    lines = [_trip(load), _their_offer(offer), vetting_line(offer)]
    lines += _offer_money(load, amount, "We offer")
    text = counter_text(load, offer, amount, args.get("note"))
    lines += [f"✉️ Approve emails {escape(offer.contact_email or '?')}:", f"<i>{escape(text)}</i>"]
    name = load.refs.shipment_id or load.id
    return f"Counter {offer.carrier()} on load {name} with {_money(amount)}?", lines


def _book_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    offer = _offer_of(args, load)
    if load is None or offer is None:
        return None
    lines = [_trip(load), _their_offer(offer), vetting_line(offer)]
    lines += _offer_money(load, offer.amount, "Carrier gets")
    if offer.contact_email:
        lines.append(f"📄 The rate confirmation goes to {escape(offer.contact_email)}.")
    else:
        lines.append("📄 No email: send the rate confirmation to the carrier yourself.")
    if live := _live_postings(load):
        lines.append(escape("Comes off the boards: " + ", ".join(live)))
    name = load.refs.shipment_id or load.id
    legal = offer.vetting.legal_name if offer.vetting else None
    who = offer.model_copy(update={"party_name": legal}).carrier() if legal else offer.carrier()
    return f"Book {who} on load {name} for {_money(offer.amount)}?", lines


APPROVAL_CARDS: dict[str, CardBuilder] = {
    "accept_tender": _accept_card,
    "decline_tender": _decline_card,
    "post_load": _post_card,
    "update_posting": _update_posting_card,
    "remove_postings": _remove_postings_card,
    "counter_offer": _counter_card,
    "book_carrier": _book_card,
    "send_message": _message_card,
}


def approval_card(approval: ApprovalRequest, load: Load | None, boards: Sequence[str] = ()) -> str:
    """The question behind the Approve button, in words: what happens if pressed."""
    if approval.card:  # written by the step that asks (HTML)
        return approval.card
    build = APPROVAL_CARDS.get(approval.action)
    card = build(approval.args, load, boards) if build else None
    title, lines = card or _generic_card(approval.action, approval.args, load)
    return "\n".join([f"🔔 <b>{escape(title)}</b>", *lines])


def decided_card(text: str, decision: str, who: str) -> str:
    return f"{text}\n\n{DECIDED.get(decision, decision)} by {escape(who)}"


# --- trucks (direction carrier) ----------------------------------------------------------

TRUCK_BUTTONS_PER_ROW = 3


def _pick_line(n: int, c: Candidate) -> list[str]:
    m = c.match
    days = f"{m.pickup_date:%m/%d}" + (f" → {m.delivery_date:%m/%d}" if m.delivery_date else "")
    market = f" · {c.market_pct:+.0%} market" if c.market_pct is not None else ""
    estimated = " (est.)" if c.miles_estimated else ""
    reload = f" · {c.reloads} out of {m.destination}" if c.reloads is not None else ""
    broker = m.broker_name or "broker ?"
    mc = f" MC {m.broker_mc}" if m.broker_mc else ""
    check = " ✓" if c.broker_check == "ok" else " (not checked)"
    posted = f"${m.rate:,.0f}" if m.rate is not None else "no rate posted"
    why = [escape(f"💬 {c.why}")] if c.why else []
    return [
        f"<b>#{n} {escape(m.lane())}</b> · {escape(days)}",
        escape(f"{posted} · {c.loaded_miles} mi{estimated} · ${c.rpm:.2f}/mi · all-in "
               f"${c.all_in_rpm:.2f} ({c.deadhead_miles} mi empty){market}{reload}"),
        escape(f"{broker}{mc}{check} · bid ${c.bid:,.0f}"),
        *why,
    ]  # fmt: skip


def shortlist_card(shortlist: Shortlist, *, truck: str, who: str, when: str) -> str:
    """The loads found for a truck marked free, best first, with what each pays."""
    head = [
        f"🚚 <b>{escape(truck)}</b> · free in {escape(shortlist.place)}, {escape(when)}",
        escape(who),
    ]
    found = (f"{shortlist.searched} loads found, {len(shortlist.excluded)} set aside"
             if shortlist.searched else "No loads found on the boards")  # fmt: skip
    by = " the dispatch agent's picks," if shortlist.by == "agent" else ""
    lines = [*head, escape(found + (f":{by} best first." if shortlist.picks else "."))]
    for n, c in enumerate(shortlist.picks, start=1):
        lines += ["", *_pick_line(n, c)]
    if shortlist.excluded:
        shown = shortlist.excluded[:3]
        lines += ["", "Set aside:"] + [escape(f"· {e.lane}: {e.reason}") for e in shown]
        if more := len(shortlist.excluded) - len(shown):
            lines.append(escape(f"· and {more} more"))
    if shortlist.notes:
        lines += ["", *(escape(f"ℹ️ {note}") for note in shortlist.notes)]
    return "\n".join(lines)


def shortlist_buttons(availability_id: str, round_: int, picks: int) -> list[list[Button]]:
    """“Bid #n” for each pick, then Refresh and Done. The list's round is in each
    button: a press on an older list is recognized and refused."""
    base = f"tk:{availability_id}:{round_}"
    bids = [(f"✉️ Bid #{n}", f"{base}:bid:{n}") for n in range(1, picks + 1)]
    rows = [bids[i : i + TRUCK_BUTTONS_PER_ROW] for i in range(0, len(bids), TRUCK_BUTTONS_PER_ROW)]
    return [*rows, [("🔄 Refresh", f"{base}:refresh"), ("✖ Done", f"{base}:done")]]


def truck_question(
    load: Load, choices: Sequence[tuple[str, str]]
) -> tuple[str, list[list[Button]]]:
    """“Which truck?” for a rate confirmation no bid or phone booking matched: a button
    per truck (label, truck id), and “Not ours”."""
    o = load.origin
    pickup = _when(o.appointment.start if o and o.appointment else None)
    rate = load.rates.linehaul
    lines = [f"🚛 <b>Which truck is rate confirmation {escape(load.refs.shipment_id or load.id)}"
             " for?</b>"]  # fmt: skip
    if load.customer_name:
        lines.append(escape(load.customer_name))
    lines.append(f"<b>{escape(load.lane())}</b>")
    lines.append(escape(f"Pickup {pickup}" + (f" · {_money(rate)}" if rate is not None else "")))
    lines.append("No bid or phone booking of ours matched it.")
    picks = [(label, f"lt:{load.id}:{truck_id}") for label, truck_id in choices]
    rows = [picks[i : i + 2] for i in range(0, len(picks), 2)]
    return "\n".join(lines), [*rows, [("✖ Not ours", f"lt:{load.id}:none")]]


def bid_card(n: int, c: Candidate, *, unit: str, to: str, subject: str, text: str) -> str:
    """The approval card of a bid: the exact email, who gets it, for how much."""
    return "\n".join(
        [
            f"🔔 <b>Bid #{n} for truck {escape(unit)}: ${c.bid:,.0f}</b>",
            escape(
                f"{c.match.lane()}, pickup {c.match.pickup_date:%m/%d} · "
                f"${c.rpm:.2f}/mi, all-in ${c.all_in_rpm:.2f}"
            ),
            f"To: {escape(to)}",
            f"Subject: {escape(subject)}",
            "",
            f"<i>{escape(text)}</i>",
        ]
    )


SENT_BUTTON = "✅ Sent"
CARD_TEXT_MAX = 3000  # a Telegram message holds 4096 characters


def _instructions(text: str) -> str:
    if len(text) > CARD_TEXT_MAX:
        text = text[:CARD_TEXT_MAX].rstrip() + "\n…"
    return f"<pre>{escape(text)}</pre>"


def _sign_line(load: Load) -> str:
    to = broker_email(load)
    where = f"send it back to {to}" if to else "send it back to the broker"
    return escape(f"✍️ Sign the rate confirmation and {where}, if not done yet.")


def _for_truck(load: Load, driver: str | None) -> str:
    unit = load.truck.unit_number if load.truck else "?"
    return f"truck {unit}" + (f" · {driver}" if driver else "")


def instructions_card(
    load: Load, driver: str | None, text: str, *, why: str | None = None
) -> tuple[str, list[list[Button]]]:
    """The driver's instructions for the dispatcher to forward, and “Sent” when done
    (the load goes dispatched)."""
    name = escape(load.refs.shipment_id or load.id)
    lines = [f"📋 <b>Instructions for {escape(_for_truck(load, driver))}</b> · load {name}"]
    if why:
        lines.append(escape(f"Not sent to the driver: {why}."))
    lines += [escape(f"Forward them to the driver, then press {SENT_BUTTON}."),
              _instructions(text), _sign_line(load)]  # fmt: skip
    return "\n".join(lines), [[(SENT_BUTTON, f"dd:{load.id}")]]


def driver_card(load: Load, driver: str, text: str) -> str:
    """The approval card of the driver's instructions: the exact message, and to whom."""
    name = escape(load.refs.shipment_id or load.id)
    to = escape(_for_truck(load, driver))
    return "\n".join(
        [
            f"🔔 <b>Send the instructions to {to}?</b> · load {name}",
            escape(
                "Approve sends them to the driver in Telegram and the load goes "
                "dispatched. Reject: you forward them yourself."
            ),
            _instructions(text),
            _sign_line(load),
        ]
    )


# Where an undecided tender stands, for its deadline reminder
RunState = Literal["card", "again", "stopped", "none"]
RUN_HINTS: dict[RunState, str] = {
    "card": "The card to accept or decline it is waiting for an answer.",
    "again": "Nobody has decided it: “Decide again” has the desk look at it with a fresh price.",
    "stopped": "Its run stopped on an error: it needs a person.",
    "none": "It has not reached the shipper desk yet.",
}
AGAIN_BUTTON = "🔁 Decide again"


def _left(delta: timedelta) -> str:
    minutes = max(0, round(delta.total_seconds() / 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def deadline_card(load: Load, now: datetime, *, overdue: bool, run: RunState) -> str:
    """The reminder before an undecided tender is due, or the notice that it is past due."""
    name = escape(load.refs.shipment_id or load.id)
    due = load.response_required_by
    if overdue:
        lines = [f"⌛ <b>Tender {name}: the response deadline passed</b>",
                 escape(f"It was due {_when(due)}. Nothing was declined automatically: "
                        "if it is still open, answer the shipper yourself.")]  # fmt: skip
    else:
        left = _left(due - now) if due else "?"
        lines = [f"⏰ <b>Tender {name}: respond by {escape(_when(due))}</b> (in {left})"]
    lines.append(_trip(load))
    lines += price_lines(load)[-1:]  # the recommendation
    if load.assigned_dispatcher:
        lines.append(f"👤 {escape(load.assigned_dispatcher)}")
    lines.append(escape(RUN_HINTS[run]))
    return "\n".join(lines)


# --- Telegram ------------------------------------------------------------------------


class TelegramNotifier:
    def __init__(self, bot: TelegramBot, config: TenantConfig, db: SystemDB) -> None:
        self.bot = bot
        self.config = config
        self.db = db

    def _chat(self, load: Load | None, to: str | None = None) -> str | None:
        name = to or (load.assigned_dispatcher if load else None)
        dispatcher = self.config.dispatcher(name)
        if dispatcher and dispatcher.telegram_id:
            return str(dispatcher.telegram_id)
        if self.bot.group_chat_id:
            return self.bot.group_chat_id
        # no group: notices without an owner go to the first dispatcher, not nowhere
        first = next((d for d in self.config.active_dispatchers if d.telegram_id), None)
        return str(first.telegram_id) if first else None

    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None:
        chats = dict.fromkeys(c for c in (self._chat(load), self.bot.group_chat_id) if c)
        if not chats:
            log.warning("no Telegram chat for load %s: set dispatchers' telegram_id", load.id)
        text = load_card(load, category)
        for chat in chats:
            if sheet is not None:
                await self.bot.send_document(chat, sheet.filename, sheet.content, caption=text)
            else:
                await self.bot.send_message(chat, text)

    async def approval(
        self,
        thread_id: str,
        approval: ApprovalRequest,
        load: Load | None,
        *,
        to: str | None = None,
    ) -> bool:
        card, _ = await asyncio.to_thread(
            self.db.card_for,
            self.config.tenant_id,
            thread_id,
            approval.id,
            load_id=load.id if load else None,
        )
        if card.message_id or card.status != "pending":
            return False  # already sent
        chat = self._chat(load, to)
        if chat is None:
            log.warning("no Telegram chat for approval %s", approval.id)
            return False
        buttons: list[Button] = [
            (label, f"ap:{card.token}:{decision}")
            for decision, label in DECISION_LABELS.items()
            if decision in approval.allowed_decisions
        ]
        boards = [pc.provider for pc in self.config.providers.get(Port.LOADBOARD, [])]
        message_id = await self.bot.send_message(
            chat, approval_card(approval, load, boards), buttons=[buttons]
        )
        await asyncio.to_thread(self.db.set_card_message, card.token, chat, str(message_id))
        return True

    async def notice(self, text: str, load: Load | None = None, *, to: str | None = None) -> None:
        chat = self._chat(load, to)
        if chat is None:
            log.warning("no Telegram chat for a notice: %s", text)
            return
        await self.bot.send_message(chat, escape(text))

    async def card(
        self, text: str, buttons: list[list[Button]], *, to: str | None = None
    ) -> str | None:
        chat = self._chat(None, to)
        if chat is None:
            log.warning("no Telegram chat for a card")
            return None
        message_id = await self.bot.send_message(chat, text, buttons=buttons)
        return f"{chat}:{message_id}"

    async def deadline(self, load: Load, text: str, *, decide_again: bool) -> None:
        chat = self._chat(load)
        if chat is None:
            log.warning("no Telegram chat for the deadline of load %s", load.id)
            return
        buttons = [[(AGAIN_BUTTON, f"again:{load.id}")]] if decide_again else None
        await self.bot.send_message(chat, text, buttons=buttons)

    async def driver(self, driver: Driver, text: str) -> str:
        if not driver.telegram_chat_id:
            raise PortError(f"{driver.name} has no Telegram id")
        return str(await self.bot.send_message(driver.telegram_chat_id, escape(text)))
