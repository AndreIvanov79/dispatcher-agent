from __future__ import annotations

from collections.abc import Sequence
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
        self.replaces_message_ids = False  # like Gmail: sent mail gets a Message-ID of its own
        self.sent_ids: list[str] = []  # the Message-IDs the outbox went out with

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
        self,
        limit: int = 50,
        *,
        since: datetime | None = None,
        label: str | None = None,
        answers_to: Sequence[str] = (),
    ) -> list[MailMessage]:
        self._record("list_unprocessed", limit=limit, since=since, label=label)
        ours = set(answers_to) if label else set()
        shown, recent = self._visible(since, label), self._visible(since, None)

        def answer(m: MailMessage) -> bool:
            return bool(ours & {*m.references, m.in_reply_to}) and m in recent

        found = [m for m in self.inbox
                 if m.message_id not in self.processed and (m in shown or answer(m))]  # fmt: skip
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
        own = f"<mock-{len(self.outbox)}@mock.local>"
        sent = own if self.replaces_message_ids else (mail.message_id or own)
        self.sent_ids.append(sent)
        return sent
