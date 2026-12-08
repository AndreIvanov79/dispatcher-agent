"""Chat/SMS messaging (Telegram, Twilio SMS/WhatsApp)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from dispatch.ports.base import Provider


class Recipient(BaseModel):
    channel: str  # "telegram" | "sms" | "whatsapp"
    address: str  # chat id or phone number


class SentMessage(BaseModel):
    provider: str
    message_id: str


class Messenger(Provider, Protocol):
    async def send(self, to: Recipient, text: str) -> SentMessage: ...
