"""Telling people: a card for every new load, a card with buttons for every approval.

The flows and the worker talk to a `Notifier`; Telegram is the first implementation.
Cards go to the load's dispatcher (their private chat with the bot), or to the group
chat when the dispatcher has no Telegram id. New-load cards also go to the group.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from dispatch.adapters.messaging.telegram import Button, TelegramBot, escape
from dispatch.adapters.storage.sheets_layout import EQUIPMENT_NAMES
from dispatch.config import TenantConfig
from dispatch.domain import Load
from dispatch.flows.base import ApprovalRequest
from dispatch.infra.system_db import SystemDB
from dispatch.ports.documents import RenderedDocument

log = logging.getLogger(__name__)

CATEGORY_TITLES = {
    "load_tender": "New load tender",
    "load_offer": "New load offer",
    "rate_confirmation": "Rate confirmation",
}
DECISION_LABELS = {"approve": "✅ Approve", "reject": "❌ Reject"}
DECIDED = {"approve": "✅ Approved", "reject": "❌ Rejected", "edit": "✏️ Edited"}


class Notifier(Protocol):
    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None: ...

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> None:
        """Send the card once; calling again for the same approval does nothing."""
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

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> None:
        if not any(kind == "approval" and data["id"] == approval.id for kind, data in self.sent):
            self.sent.append(("approval", {"id": approval.id, "action": approval.action,
                                           "thread_id": thread_id}))  # fmt: skip

    async def notice(self, text: str, load: Load | None = None) -> None:
        self.sent.append(("notice", text))
        log.info("notice: %s", text)


# --- card text (Telegram HTML) -------------------------------------------------------


def _when(dt: datetime | None) -> str:
    return f"{dt:%a %m/%d %H:%M}" if dt else "?"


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
    facts = [EQUIPMENT_NAMES[load.equipment] if load.equipment else None,
             f"{load.weight_lbs:,} lbs" if load.weight_lbs is not None else None,
             commodity if (commodity := load.commodity) else None]  # fmt: skip
    rate = load.rates.sell_rate or load.rates.linehaul
    if rate is not None:
        facts.append(f"${rate:,.2f}")
    lines.append(escape(" · ".join(f for f in facts if f)))
    if load.response_required_by:
        lines.append(f"⏰ Respond by {escape(_when(load.response_required_by))}")
    if load.assigned_dispatcher:
        lines.append(f"👤 {escape(load.assigned_dispatcher)}")
    if load.low_confidence_fields:
        lines.append("⚠️ Check: " + escape(", ".join(load.low_confidence_fields)))
    return "\n".join(lines)


def approval_card(approval: ApprovalRequest, load: Load | None) -> str:
    subject = f" · {escape(load.refs.shipment_id or load.id)}" if load else ""
    lines = [f"🔔 <b>Approval needed</b>{subject}"]
    if load:
        lines.append(escape(load.lane()))
    lines.append(f"<b>{escape(approval.action)}</b>")
    args = json.dumps(approval.args, ensure_ascii=False, default=str)
    lines.append(f"<code>{escape(args[:600])}</code>")
    reason = approval.description.rpartition("Policy: ")[2].rstrip(".")
    if reason and reason != approval.description:
        lines.append(f"Policy: {escape(reason)}")
    return "\n".join(lines)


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

    async def approval(self, thread_id: str, approval: ApprovalRequest, load: Load | None) -> None:
        card, _ = await asyncio.to_thread(
            self.db.card_for,
            self.config.tenant_id,
            thread_id,
            approval.id,
            load_id=load.id if load else None,
        )
        if card.message_id or card.status != "pending":
            return  # already sent
        chat = self._chat(load)
        if chat is None:
            log.warning("no Telegram chat for approval %s", approval.id)
            return
        buttons: list[Button] = [
            (label, f"ap:{card.token}:{decision}")
            for decision, label in DECISION_LABELS.items()
            if decision in approval.allowed_decisions
        ]
        message_id = await self.bot.send_message(
            chat, approval_card(approval, load), buttons=[buttons]
        )
        await asyncio.to_thread(self.db.set_card_message, card.token, chat, str(message_id))

    async def notice(self, text: str, load: Load | None = None) -> None:
        chat = self._chat(load)
        if chat is None:
            log.warning("no Telegram chat for a notice: %s", text)
            return
        await self.bot.send_message(chat, escape(text))
