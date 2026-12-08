"""EDI with shippers (Orderful, Stedi): 990 tender response, 214 status, 210 invoice."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from dispatch.ports.base import Provider


class EdiAck(BaseModel):
    provider: str
    transaction_set: Literal["990", "214", "210"]
    control_number: str


class EdiProvider(Provider, Protocol):
    async def send_990(self, load_id: str, accept: bool, reason: str | None = None) -> EdiAck: ...

    async def send_214(self, load_id: str, status_code: str, location: str | None) -> EdiAck: ...

    async def send_210(self, load_id: str, invoice_external_id: str) -> EdiAck: ...
