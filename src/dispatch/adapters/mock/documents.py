from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import Load
from dispatch.ports.base import Capability, Port
from dispatch.ports.documents import DocumentKind, RenderedDocument
from dispatch.registry import register


@register(Port.DOCUMENTS, "mock")
class MockDocuments(CallRecorder):
    """Renders a plain-text stand-in; the PDF renderer arrives in phase 1."""

    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.RENDER_DOCUMENT})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def render(self, kind: DocumentKind, load: Load) -> RenderedDocument:
        self._record("render", kind=kind, load_id=load.id)
        text = f"{kind.upper()} for {load.refs.shipment_id or load.id}\n{load.lane()}\n"
        return RenderedDocument(
            kind=kind,
            filename=f"{kind}_{load.refs.shipment_id or load.id}.txt",
            mime_type="text/plain",
            content=text.encode(),
        )
