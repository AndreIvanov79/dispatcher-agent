from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, Port
from dispatch.ports.messaging import Recipient, SentMessage
from dispatch.registry import register


@register(Port.MESSAGING, "mock")
class MockMessenger(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.SEND_MESSAGE})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def send(self, to: Recipient, text: str) -> SentMessage:
        self._record("send", to=to.model_dump(), text=text)
        return SentMessage(provider=self.provider, message_id=f"msg-{len(self.calls)}")
