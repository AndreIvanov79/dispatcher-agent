from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, Port
from dispatch.ports.factoring import FactoringSubmission
from dispatch.registry import register


@register(Port.FACTORING, "mock")
class MockFactoring(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.FACTOR})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def submit(
        self, load_id: str, invoice_external_id: str, document_ids: list[str]
    ) -> FactoringSubmission:
        self._record("submit", load_id=load_id, invoice=invoice_external_id, documents=document_ids)
        return FactoringSubmission(
            provider=self.provider, submission_id=f"FCT-{load_id}", status="submitted"
        )
