from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, Port
from dispatch.ports.mail import MailMessage, OutgoingMail
from dispatch.registry import register


@register(Port.MAIL, "mock")
class MockMailbox(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.MAIL_READ, Capability.MAIL_SEND}
    )

    def __init__(self, messages: list[MailMessage] | None = None, **options: Any) -> None:
        super().__init__(**options)
        self.inbox: list[MailMessage] = list(messages or [])
        self.processed: set[str] = set()
        self.labels: dict[str, set[str]] = {}  # message_id → labels (for `label=`)
        self.outbox: list[OutgoingMail] = []

    @staticmethod
    def ref(message: MailMessage) -> str:
        return message.provider_ref or message.message_id

    def _visible(self, since: datetime | None, label: str | None) -> list[MailMessage]:
        return [
            m
            for m in self.inbox
            if (since is None or m.received_at >= since)
            and (label is None or label in self.labels.get(m.message_id, set()))
        ]

    async def list_unprocessed(
        self, limit: int = 50, *, since: datetime | None = None, label: str | None = None
    ) -> list[MailMessage]:
        self._record("list_unprocessed", limit=limit, since=since, label=label)
        found = [m for m in self._visible(since, label) if m.message_id not in self.processed]
        return found[:limit]

    async def list_refs(
        self, *, since: datetime, label: str | None = None, limit: int = 2000
    ) -> list[str]:
        self._record("list_refs", since=since, label=label)
        return [self.ref(m) for m in self._visible(since, label)][:limit]

    async def fetch(self, provider_ref: str, *, label: str | None = None) -> MailMessage | None:
        self._record("fetch", provider_ref=provider_ref)
        return next((m for m in self.inbox if self.ref(m) == provider_ref), None)

    async def mark_processed(self, message: MailMessage) -> None:
        self._record("mark_processed", message_id=message.message_id)
        self.processed.add(message.message_id)

    async def send(self, mail: OutgoingMail) -> str:
        self._record("send", to=mail.to, subject=mail.subject)
        self.outbox.append(mail)
        return mail.message_id or f"<mock-{len(self.outbox)}@mock.local>"
