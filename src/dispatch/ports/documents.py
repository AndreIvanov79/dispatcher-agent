"""Document rendering (load sheet, rate confirmation, BOL, invoice)."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from dispatch.domain import Load
from dispatch.ports.base import Provider

DocumentKind = Literal["load_sheet", "rate_confirmation", "bol", "invoice"]


class RenderedDocument(BaseModel):
    kind: DocumentKind
    filename: str
    mime_type: str
    content: bytes


class DocumentRenderer(Provider, Protocol):
    async def render(self, kind: DocumentKind, load: Load) -> RenderedDocument: ...
