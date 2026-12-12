"""Inbound/outbound email port (Gmail, Microsoft Graph, IMAP)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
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
    in_reply_to: str | None = None  # the Message-ID this one answers
    references: list[str] = Field(default_factory=list)  # Message-IDs of the thread


class OutgoingMail(BaseModel):
    to: list[str]
    cc: list[str] = Field(default_factory=list)
    subject: str
    body_text: str
    in_reply_to: str | None = None  # RFC Message-ID of the message answered
    thread_id: str | None = None  # the provider's thread, to keep a reply in it
    message_id: str | None = Field(
        default=None,
        description="RFC Message-ID to send with: a stable one makes a resend recognizable "
        "and links the answers to it; default: a new one",
    )
    attachments: list[Attachment] = Field(default_factory=list)


class MailProvider(Provider, Protocol):
    """`label` narrows reading to one Gmail label or IMAP folder (None: the inbox);
    `since` to mail received at or after that moment (None: the adapter's default
    window)."""

    async def list_unprocessed(
        self,
        limit: int = 50,
        *,
        since: datetime | None = None,
        label: str | None = None,
        answers_to: Sequence[str] = (),
    ) -> list[MailMessage]:
        """Messages not yet marked processed, oldest first. Listing marks nothing.
        With a label, answers to `answers_to` (Message-IDs of mail we sent) are read
        too: they come without the label, and Gmail cannot label a single answer.
        (IMAP reads the folder only.)"""
        ...

    async def list_refs(
        self, *, since: datetime, label: str | None = None, limit: int = 2000
    ) -> list[str]:
        """`provider_ref` of every message since then, processed or not: a cheap list
        to check against what was recorded, without downloading the messages."""
        ...

    async def fetch(self, provider_ref: str, *, label: str | None = None) -> MailMessage | None:
        """One message by its `provider_ref`; None when it is gone."""
        ...

    async def mark_processed(self, message: MailMessage) -> None:
        """Hide the message from `list_unprocessed` (a label, a flag or a folder)."""
        ...

    async def send(self, mail: OutgoingMail) -> str:
        """Send; return the RFC Message-ID the mail went out with. It may not be
        `mail.message_id`: Gmail replaces it with its own, and answers point at that one."""
        ...
