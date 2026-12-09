from __future__ import annotations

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
        self.outbox: list[OutgoingMail] = []

    async def list_unprocessed(self, limit: int = 50) -> list[MailMessage]:
        self._record("list_unprocessed", limit=limit)
        return [m for m in self.inbox if m.message_id not in self.processed][:limit]

    async def mark_processed(self, message: MailMessage) -> None:
        self._record("mark_processed", message_id=message.message_id)
        self.processed.add(message.message_id)

    async def send(self, mail: OutgoingMail) -> str:
        self._record("send", to=mail.to, subject=mail.subject)
        self.outbox.append(mail)
        return f"<mock-{len(self.outbox)}@mock.local>"
