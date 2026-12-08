from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, Port
from dispatch.ports.edi import EdiAck
from dispatch.registry import register


@register(Port.EDI, "mock")
class MockEdi(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.EDI_990, Capability.EDI_214, Capability.EDI_210}
    )

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    def _ack(self, ts: str) -> EdiAck:
        return EdiAck(
            provider=self.provider,
            transaction_set=ts,
            control_number=f"{len(self.calls):09d}",
        )

    async def send_990(self, load_id: str, accept: bool, reason: str | None = None) -> EdiAck:
        self._record("send_990", load_id=load_id, accept=accept, reason=reason)
        return self._ack("990")

    async def send_214(self, load_id: str, status_code: str, location: str | None) -> EdiAck:
        self._record("send_214", load_id=load_id, status_code=status_code, location=location)
        return self._ack("214")

    async def send_210(self, load_id: str, invoice_external_id: str) -> EdiAck:
        self._record("send_210", load_id=load_id, invoice=invoice_external_id)
        return self._ack("210")
