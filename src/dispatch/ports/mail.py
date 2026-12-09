"""Inbound/outbound email port (Gmail, Microsoft Graph, IMAP)."""

from __future__ import annotations

from typing import Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from dispatch.ports.base import Provider


class Attachment(BaseModel):
    # base64 in JSON: attachments travel in graph checkpoints, and PDFs are not UTF-8
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    filename: str
    mime_type: str
    content: bytes
    inline: bool = False  # shown in the body (pasted screenshot, signature logo)


class MailMessage(BaseModel):
    message_id: str  # RFC 5322 Message-ID: the idempotency key for intake
    provider_ref: str | None = None  # the mailbox's own id (Gmail id, IMAP UIDVALIDITY:UID)
    thread_id: str | None = None
    sender: str  # the address: tenders@shipper.example
    sender_name: str | None = None
    to: list[str] = Field(default_factory=list)
    cc: list[str] = Field(default_factory=list)
    subject: str
    body_text: str  # the plain-text part, or the HTML part as text (tables as `a | b`)
    body_html: str | None = None
    received_at: AwareDatetime
    attachments: list[Attachment] = Field(default_factory=list)


class OutgoingMail(BaseModel):
    to: list[str]
    cc: list[str] = Field(default_factory=list)
    subject: str
    body_text: str
    in_reply_to: str | None = None  # RFC Message-ID of the message answered
    thread_id: str | None = None  # the provider's thread, to keep a reply in it
    attachments: list[Attachment] = Field(default_factory=list)


class MailProvider(Provider, Protocol):
    async def list_unprocessed(self, limit: int = 50) -> list[MailMessage]:
        """Messages not yet marked processed, oldest first. Listing marks nothing."""
        ...

    async def mark_processed(self, message: MailMessage) -> None:
        """Hide the message from `list_unprocessed` (a label, a flag or a folder)."""
        ...

    async def send(self, mail: OutgoingMail) -> str:
        """Send and return the provider message id."""
        ...
