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
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol

from dispatch.adapters.messaging.telegram import Button, TelegramBot, escape
from dispatch.adapters.storage.sheets_layout import EQUIPMENT_NAMES
from dispatch.config import TenantConfig
from dispatch.domain import EquipmentType, Load
from dispatch.flows.base import ApprovalRequest
from dispatch.infra.system_db import SystemDB
from dispatch.ports.base import Port
from dispatch.ports.documents import RenderedDocument
from dispatch.tools.replies import accept_text, decline_text

log = logging.getLogger(__name__)

CATEGORY_TITLES = {
    "load_tender": "New load tender",
    "load_offer": "New load offer",
    "rate_confirmation": "Rate confirmation",
    "updated": "Load updated",
}
DECISION_LABELS = {"approve": "✅ Approve", "reject": "❌ Reject"}
DECIDED = {"approve": "✅ Approved", "reject": "❌ Rejected", "edit": "✏️ Edited"}
EQUIPMENT_LABELS = {
    EquipmentType.VAN: "Dry van",
    EquipmentType.REEFER: "Reefer",
    EquipmentType.FLATBED: "Flatbed",
    EquipmentType.STEP_DECK: "Step deck",
    EquipmentType.POWER_ONLY: "Power only",
    EquipmentType.OTHER: "Other equipment",
}


class Notifier(Protocol):
    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None: ...

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> bool:
        """Send the card once; calling again for the same approval does nothing.
        Returns whether a card was sent now."""
        ...

    async def notice(self, text: str, load: Load | None = None) -> None: ...


@dataclass
class RecordingNotifier:
    """Keeps what would have been sent (offline runs, tests)."""

    sent: list[tuple[str, Any]] = field(default_factory=list)

    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None:
        self.sent.append(("new_load", {"load_id": load.id, "category": category,
                                       "sheet": sheet.filename if sheet else None}))  # fmt: skip
        log.info("new %s %s (%s)", category, load.refs.shipment_id or load.id, load.lane())

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> bool:
        if any(kind == "approval" and data["id"] == approval.id for kind, data in self.sent):
            return False
        self.sent.append(("approval", {"id": approval.id, "action": approval.action,
                                       "thread_id": thread_id}))  # fmt: skip
        return True

    async def notice(self, text: str, load: Load | None = None) -> None:
        self.sent.append(("notice", text))
        log.info("notice: %s", text)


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


def _accept_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load)]
    pays, carrier = _tender_pays(load), load.rates.buy_rate
    money = [f"Tender pays {_money(pays)}"] if pays is not None else []
    if carrier is not None:
        money.append(f"market carrier rate {_money(carrier)}")
        if pays is not None:
            money.append(f"margin ≈ {_money(pays - carrier)}")
    if money:
        lines.append(escape(" · ".join(money)))
    lines += _shipper_gets(load, accept_text(load, args.get("note")))
    return f"Accept tender {load.refs.shipment_id or load.id}?", lines


def _decline_card(args: dict[str, Any], load: Load | None, _: Sequence[str]) -> Card | None:
    if load is None:
        return None
    lines = [_trip(load)]
    if (pays := _tender_pays(load)) is not None:
        lines.append(escape(f"Tender pays {_money(pays)}"))
    lines += _shipper_gets(load, decline_text(load, str(args.get("reason") or "")))
    return f"Decline tender {load.refs.shipment_id or load.id}?", lines


def _post_card(args: dict[str, Any], load: Load | None, boards: Sequence[str]) -> Card | None:
    if load is None:
        return None
    where = f"load boards ({', '.join(boards)})" if boards else "load boards"
    lines = [_trip(load)]
    try:
        offered: Decimal | None = Decimal(str(args.get("rate")))
    except ArithmeticError:
        offered = None
    money = [f"Carriers are offered {_money(offered)}"] if offered is not None else []
    if (pays := _tender_pays(load)) is not None:
        money.append(f"tender pays {_money(pays)}")
        if offered is not None:
            money.append(f"margin {_money(pays - offered)}")
    if money:
        lines.append(escape(" · ".join(money)))
    if comments := args.get("comments"):
        lines.append(f"For carriers: <i>{escape(str(comments))}</i>")
    return f"Post load {load.refs.shipment_id or load.id} to {where}?", lines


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


APPROVAL_CARDS: dict[str, CardBuilder] = {
    "accept_tender": _accept_card,
    "decline_tender": _decline_card,
    "post_load": _post_card,
    "send_message": _message_card,
}


def approval_card(approval: ApprovalRequest, load: Load | None, boards: Sequence[str] = ()) -> str:
    """The question behind the Approve button, in words: what happens if pressed."""
    build = APPROVAL_CARDS.get(approval.action)
    card = build(approval.args, load, boards) if build else None
    title, lines = card or _generic_card(approval.action, approval.args, load)
    return "\n".join([f"🔔 <b>{escape(title)}</b>", *lines])


def decided_card(text: str, decision: str, who: str) -> str:
    return f"{text}\n\n{DECIDED.get(decision, decision)} by {escape(who)}"


# --- Telegram ------------------------------------------------------------------------


class TelegramNotifier:
    def __init__(self, bot: TelegramBot, config: TenantConfig, db: SystemDB) -> None:
        self.bot = bot
        self.config = config
        self.db = db

    def _chat(self, load: Load | None) -> str | None:
        dispatcher = self.config.dispatcher(load.assigned_dispatcher) if load else None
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

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> bool:
        card, _ = await asyncio.to_thread(
            self.db.card_for,
            self.config.tenant_id,
            thread_id,
            approval.id,
            load_id=load.id if load else None,
        )
        if card.message_id or card.status != "pending":
            return False  # already sent
        chat = self._chat(load)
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

    async def notice(self, text: str, load: Load | None = None) -> None:
        chat = self._chat(load)
        if chat is None:
            log.warning("no Telegram chat for a notice: %s", text)
            return
        await self.bot.send_message(chat, escape(text))
