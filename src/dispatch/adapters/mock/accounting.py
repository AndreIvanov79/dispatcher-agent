from __future__ import annotations

from decimal import Decimal
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.accounting import ExternalInvoice, InvoiceDraft
from dispatch.ports.base import Capability, NotFoundError, Port
from dispatch.registry import register


@register(Port.ACCOUNTING, "mock")
class MockAccounting(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.INVOICE})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.invoices: dict[str, ExternalInvoice] = {}

    async def create_invoice(self, draft: InvoiceDraft) -> ExternalInvoice:
        self._record("create_invoice", draft=draft.model_dump(mode="json"))
        invoice = ExternalInvoice(
            provider=self.provider,
            external_id=f"INV-{len(self.invoices) + 1:05d}",
            status="draft",
            total=sum((line.amount for line in draft.lines), Decimal(0)),
        )
        self.invoices[invoice.external_id] = invoice
        return invoice

    async def get_invoice(self, external_id: str) -> ExternalInvoice:
        self._record("get_invoice", external_id=external_id)
        if external_id not in self.invoices:
            raise NotFoundError(external_id)
        return self.invoices[external_id]
