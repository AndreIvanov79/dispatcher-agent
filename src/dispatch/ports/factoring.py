"""Freight factoring (RTS, Triumph, OTR Solutions...)."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from dispatch.ports.base import Provider


class FactoringSubmission(BaseModel):
    provider: str
    submission_id: str
    status: Literal["submitted", "approved", "funded", "rejected"]


class FactoringProvider(Provider, Protocol):
    async def submit(
        self, load_id: str, invoice_external_id: str, document_ids: list[str]
    ) -> FactoringSubmission: ...
