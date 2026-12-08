"""Accounting (QuickBooks Online, Xero)."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from dispatch.ports.base import Provider


class InvoiceLine(BaseModel):
    description: str
    amount: Decimal


class InvoiceDraft(BaseModel):
    load_id: str
    customer_name: str
    lines: list[InvoiceLine] = Field(min_length=1)
    currency: str = "USD"


class ExternalInvoice(BaseModel):
    provider: str
    external_id: str
    status: Literal["draft", "sent", "paid", "void"]
    total: Decimal


class AccountingProvider(Provider, Protocol):
    async def create_invoice(self, draft: InvoiceDraft) -> ExternalInvoice: ...

    async def get_invoice(self, external_id: str) -> ExternalInvoice: ...
