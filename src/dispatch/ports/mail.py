"""Inbound/outbound email port (Gmail, Microsoft Graph, IMAP)."""

from __future__ import annotations

from typing import Protocol

from pydantic import AwareDatetime, BaseModel, Field

from dispatch.ports.base import Provider


class Attachment(BaseModel):
    filename: str
    mime_type: str
    content: bytes


class MailMessage(BaseModel):
    message_id: str  # RFC 5322 Message-ID: the idempotency key for intake
    thread_id: str | None = None
    sender: str
    to: list[str] = Field(default_factory=list)
    subject: str
    body_text: str
    received_at: AwareDatetime
    attachments: list[Attachment] = Field(default_factory=list)


class OutgoingMail(BaseModel):
    to: list[str]
    subject: str
    body_text: str
    in_reply_to: str | None = None
    attachments: list[Attachment] = Field(default_factory=list)


class MailProvider(Provider, Protocol):
    async def list_unprocessed(self, limit: int = 50) -> list[MailMessage]: ...

    async def mark_processed(self, message_id: str) -> None: ...

    async def send(self, mail: OutgoingMail) -> str:
        """Send and return the provider message id."""
        ...
