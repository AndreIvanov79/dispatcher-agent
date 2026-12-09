"""Inbound steps around extraction, the parts that do not depend on the agent runtime.

    email → intake → (carries a load?) → extract → assign → documents → notify → tender…
                   → (an update or a carrier writing?) → notice

Every step can run twice without doing anything twice: a retried email finds its load,
its dispatcher, its documents and its card already there.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dispatch.adapters.documents.pdf import PdfDocuments
from dispatch.config import OcrSettings
from dispatch.domain import Load
from dispatch.extraction.attachments import ModelInput, model_input, reads_images
from dispatch.flows.tender import TenderContext
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.idempotency import IdempotencyStore
from dispatch.intake import LlmTriager, MailCategory, triage
from dispatch.notify import Notifier, RecordingNotifier
from dispatch.ports.base import Capability, CapabilityNotSupportedError, Port
from dispatch.ports.documents import DocumentRenderer, RenderedDocument
from dispatch.ports.mail import MailMessage

if TYPE_CHECKING:
    from dispatch.extraction.ocr import OcrEngine

Rotation = Callable[[str, int], int]  # (tenant, size) → index, shared across workers

NOTICE_CATEGORIES = frozenset({MailCategory.LOAD_UPDATE, MailCategory.CARRIER_MESSAGE})


def mail_thread_id(tenant_id: str, message_id: str) -> str:
    """One graph thread per email."""
    return f"{tenant_id}:mail:{hashlib.sha1(message_id.encode()).hexdigest()[:16]}"


def _memory_rotation() -> Rotation:
    counter = itertools.count()
    return lambda _tenant, size: next(counter) % size


@dataclass
class InboundServices:
    notifier: Notifier = field(default_factory=RecordingNotifier)
    document_store: LocalDocumentStore | None = None  # None: no documents kept
    rotation: Rotation = field(default_factory=_memory_rotation)
    renderer: DocumentRenderer | None = None  # default: the built-in PDF renderer


def renderer_for(ctx: TenderContext, services: InboundServices) -> DocumentRenderer:
    if services.renderer is not None:
        return services.renderer
    try:
        configured = ctx.providers.first(Port.DOCUMENTS, Capability.RENDER_DOCUMENT)
    except CapabilityNotSupportedError:
        configured = None
    if isinstance(configured, PdfDocuments) or configured is None:
        company = ctx.config.company.model_dump()
        return PdfDocuments(tenant_id=ctx.config.tenant_id, company=company)
    renderer: DocumentRenderer = configured
    return renderer


async def classify(
    msg: MailMessage, llm: LlmTriager, ocr: OcrEngine | OcrSettings | None = None
) -> dict[str, str]:
    """Sort the email. A screenshot-only email is sorted from its image (or OCR text)."""

    async def data() -> str | ModelInput:
        return await model_input(
            msg, reads_images=reads_images(llm), ocr=ocr, only_if_little_text=True
        )

    result, source = await triage(data, msg.body_text, llm)
    return {"category": result.category.value, "intake_source": source,
            "triage_reason": result.reason}  # fmt: skip


async def assign(ctx: TenderContext, services: InboundServices, load_id: str) -> dict[str, str]:
    """Round-robin among the active dispatchers; a load keeps its dispatcher."""
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    if load.assigned_dispatcher:
        return {"assigned_dispatcher": load.assigned_dispatcher}
    active = ctx.config.active_dispatchers
    if not active:
        return {}
    index = await asyncio.to_thread(services.rotation, ctx.config.tenant_id, len(active))
    name = active[index].name
    await repo.upsert(
        load.model_copy(update={"assigned_dispatcher": name}), expected_version=load.version
    )
    return {"assigned_dispatcher": name}


async def store_documents(
    ctx: TenderContext,
    services: InboundServices,
    msg: MailMessage,
    load_id: str,
    *,
    refresh: bool = False,
) -> None:
    """Keep the email's attachments and a fresh load sheet with the load. A load that
    already has a sheet gets a new one only with `refresh` (its data changed)."""
    store = services.document_store
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    if store is None or (not refresh and any(d.kind == "load_sheet" for d in load.documents)):
        return
    tenant = ctx.config.tenant_id
    refs = []
    for a in msg.attachments:
        kind = "tender" if a.mime_type == "application/pdf" else "attachment"
        refs.append(await store.put(tenant, load_id, kind=kind, filename=a.filename,
                                    mime_type=a.mime_type, content=a.content))  # fmt: skip
    sheet = await renderer_for(ctx, services).render("load_sheet", load)
    refs.append(await store.put(tenant, load_id, kind="load_sheet", filename=sheet.filename,
                                mime_type=sheet.mime_type, content=sheet.content))  # fmt: skip
    await repo.upsert(
        load.model_copy(update={"documents": [*load.documents, *refs]}),
        expected_version=load.version,
    )


async def notify_new_load(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    load_id: str,
    category: str,
) -> None:
    key = f"{ctx.config.tenant_id}:card:{load_id}"
    if idempotency.get(key):
        return
    load = await ctx.providers.storage.get(load_id)
    await services.notifier.new_load(load, await _latest_sheet(services, load), category)
    idempotency.put(key, "sent")


async def _latest_sheet(services: InboundServices, load: Load) -> RenderedDocument | None:
    ref = next((d for d in reversed(load.documents) if d.kind == "load_sheet"), None)
    if ref is None or services.document_store is None:
        return None
    content = await services.document_store.get(ref)
    return RenderedDocument(kind="load_sheet", filename=ref.filename,
                            mime_type=ref.mime_type, content=content)  # fmt: skip


async def repeat(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    load_id: str,
    changes: list[str],
    *,
    updated: bool,
) -> None:
    """A shipment that came again: no second load. People hear what changed; an updated
    load gets a fresh sheet and card, an answered one is left as agreed."""
    key = f"{ctx.config.tenant_id}:repeat:{msg.message_id}"
    if idempotency.get(key):
        return
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    name = load.refs.shipment_id or load.id
    if not changes:
        text = f"♻️ Load {name} came again, nothing new: {msg.subject}\nfrom {msg.sender}"
    elif updated:
        text = f"♻️ Load {name} updated from a new email: " + "; ".join(changes)
    else:
        status = load.status.value.replace("_", " ")
        text = (f"♻️ New email about load {name} ({status}) differs: " + "; ".join(changes)
                + ".\nThe load was not changed: settle it with the shipper.")  # fmt: skip
    await services.notifier.notice(text, load)
    if updated and changes:
        await store_documents(ctx, services, msg, load_id, refresh=True)
        load = await repo.get(load_id)
        await services.notifier.new_load(load, await _latest_sheet(services, load), "updated")
    idempotency.put(key, "sent")


async def notice(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    category: str,
    reason: str,
) -> None:
    """An update or a carrier's message: tell people, no load is created."""
    key = f"{ctx.config.tenant_id}:notice:{msg.message_id}"
    if idempotency.get(key):
        return
    label = category.replace("_", " ")
    text = f"📨 {label}: {msg.subject}\nfrom {msg.sender}\n{reason}"
    await services.notifier.notice(text)
    idempotency.put(key, "sent")
