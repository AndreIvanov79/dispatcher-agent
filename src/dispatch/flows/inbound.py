"""Inbound steps around extraction, the parts that do not depend on the agent runtime.

    email → intake → (carries a load?) → extract → assign → documents → notify → tender…
                   → (a carrier writing?) → offer → (on one of our loads) the offer kept
                                                  → (no load, no price) notice
                   → (an update?) → notice

An answer to mail we sent about a load skips sorting: it is the carrier's, on that load.

Every step can run twice without doing anything twice: a retried email finds its load,
its dispatcher, its documents and its card already there.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from dispatch import offers
from dispatch.adapters.documents.pdf import PdfDocuments
from dispatch.availability import Availabilities, MemoryAvailabilities
from dispatch.config import OcrSettings
from dispatch.domain import Direction, DocumentRef, Load, LoadStatus, Offer
from dispatch.extraction.attachments import ModelInput, model_input, reads_images
from dispatch.flows.tender import TenderContext
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.idempotency import IdempotencyStore
from dispatch.infra.mail_links import MailLink, MailLinks, MemoryMailLinks
from dispatch.intake import LlmTriager, MailCategory, triage
from dispatch.notify import Notifier, RecordingNotifier
from dispatch.ports.base import (
    Capability,
    CapabilityNotSupportedError,
    ConflictError,
    NotFoundError,
    Port,
)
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


class LoadEvents(Protocol):
    """The queue the worker drains into the loads' runs (`SystemDB`; memory in tests)."""

    def add_event(
        self,
        tenant_id: str,
        load_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        dedupe_key: str | None = None,
    ) -> bool: ...


@dataclass
class MemoryEvents:
    queued: list[dict[str, Any]] = field(default_factory=list)

    def add_event(
        self,
        tenant_id: str,
        load_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        dedupe_key: str | None = None,
    ) -> bool:
        if dedupe_key and any(e["dedupe_key"] == dedupe_key for e in self.queued):
            return False
        self.queued.append({"tenant_id": tenant_id, "load_id": load_id, "kind": kind,
                            "payload": payload or {}, "dedupe_key": dedupe_key})  # fmt: skip
        return True


@dataclass
class InboundServices:
    notifier: Notifier = field(default_factory=RecordingNotifier)
    document_store: LocalDocumentStore | None = None  # None: no documents kept
    rotation: Rotation = field(default_factory=_memory_rotation)
    renderer: DocumentRenderer | None = None  # default: the built-in PDF renderer
    mail_links: MailLinks = field(default_factory=MemoryMailLinks)
    events: LoadEvents = field(default_factory=MemoryEvents)
    availabilities: Availabilities = field(default_factory=MemoryAvailabilities)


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
    sheet: bool = True,
    pdf_kind: str = "tender",
) -> None:
    """Keep the email's attachments and a fresh load sheet with the load. A load that
    already has a sheet gets a new one only with `refresh` (its data changed); with
    `sheet=False` only the attachments are kept."""
    store = services.document_store
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    has_sheet = any(d.kind == "load_sheet" for d in load.documents)
    if store is None or (sheet and not refresh and has_sheet):
        return
    tenant = ctx.config.tenant_id
    refs = []
    for a in msg.attachments:
        kind = pdf_kind if a.mime_type == "application/pdf" else "attachment"
        refs.append(await store.put(tenant, load_id, kind=kind, filename=a.filename,
                                    mime_type=a.mime_type, content=a.content))  # fmt: skip
    if sheet:
        made = await renderer_for(ctx, services).render("load_sheet", load)
        refs.append(await store.put(tenant, load_id, kind="load_sheet", filename=made.filename,
                                    mime_type=made.mime_type, content=made.content))  # fmt: skip
    if not refs:
        return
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
        other = "broker" if load.direction is Direction.CARRIER else "shipper"
        text = (f"♻️ New email about load {name} ({status}) differs: " + "; ".join(changes)
                + f".\nThe load was not changed: settle it with the {other}.")  # fmt: skip
    await services.notifier.notice(text, load)
    carrier = load.direction is Direction.CARRIER  # a broker's rate con: kept all the same
    pdf = "rate_confirmation" if carrier else "tender"
    if updated and changes:
        await store_documents(ctx, services, msg, load_id, refresh=True, pdf_kind=pdf)
        load = await repo.get(load_id)
        await services.notifier.new_load(load, await _latest_sheet(services, load), "updated")
    elif carrier:
        await store_documents(ctx, services, msg, load_id, sheet=False, pdf_kind=pdf)
    idempotency.put(key, "sent")


async def notice(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    category: str,
    reason: str,
    load_id: str | None = None,
) -> None:
    """An update or a carrier's message: tell people, no load is created. With a load,
    its dispatcher hears it."""
    key = f"{ctx.config.tenant_id}:notice:{msg.message_id}"
    if idempotency.get(key):
        return
    load = await ctx.providers.storage.get(load_id) if load_id else None
    label = category.replace("_", " ")
    about = f" about load {load.refs.shipment_id or load.id}" if load else ""
    text = f"📨 {label}{about}: {msg.subject}\nfrom {msg.sender}\n{reason}"
    await services.notifier.notice(text, load)
    idempotency.put(key, "sent")


# --- carriers' offers ------------------------------------------------------------------


async def mail_link(
    ctx: TenderContext, services: InboundServices, msg: MailMessage
) -> MailLink | None:
    """The mail of ours this email answers (In-Reply-To, References), if any."""
    if not (thread := offers.mail_thread(msg)):
        return None
    return await asyncio.to_thread(services.mail_links.link_of, ctx.config.tenant_id, thread)


async def take_offer(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    reader: offers.OfferReader,
    answers: MailLink | None = None,
) -> dict[str, Any]:
    """A carrier's email: find the load, read the offer, keep it and wake the load's run.
    On a booked load it is the rate confirmation coming back. Returns the state values;
    `offer_note` says why nothing was kept."""
    storage = ctx.providers.storage
    if answers is not None:
        try:
            load, how = await storage.get(answers.load_id), "an answer to our mail about it"
        except NotFoundError:
            return {"load_id": None, "offer_note": "It answers our mail about load "
                    f"{answers.load_id}, which is gone."}  # fmt: skip
    else:
        found, how = await offers.link(storage, msg)
        if found is None:
            return {"offer_note": f"Not linked to a load: {how}."}
        load = found
    if load.carrier is not None:
        return await rate_con_reply(ctx, services, idempotency, msg, load)
    countered = None
    if answers is not None and answers.kind == "counter_offer":
        countered = next((o for o in load.offers if o.id == answers.offer_id), None)
    ours = [n for n in (ctx.config.company.mc_number,) if n]
    reading, source = await offers.read_offer(msg, reader, ours=ours)
    values: dict[str, Any] = {"load_id": load.id, "offer_source": source}
    offer = offers.offer_from_email(load, msg, reading, countered)
    if offer is None:
        return {**values, "offer_note": f"Linked to the load by {how}; no price in it."}
    try:
        load, _ = await offers.record(storage, offer)
    except ValueError as exc:
        return {**values, "offer_note": f"An offer of ${offer.amount:,.2f}, not kept: {exc}."}
    await offer_kept(ctx, services, idempotency, load, offer)
    return {**values, "offer_id": offer.id}


async def rate_con_reply(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    msg: MailMessage,
    load: Load,
) -> dict[str, Any]:
    """The booked carrier writes back: with a file attached, it is the signed rate
    confirmation; it is kept with the load and the load's run moves on to dispatched."""
    name = load.refs.shipment_id or load.id
    files = [a for a in msg.attachments if not a.inline]
    if load.status is not LoadStatus.BOOKED:
        status = load.status.value.replace("_", " ")
        return {"load_id": load.id, "offer_note": f"About load {name}, which is {status}."}
    if not files:
        note = f"The booked carrier writes about load {name}, no signed rate confirmation attached."
        return {"load_id": load.id, "offer_note": note}
    tenant = ctx.config.tenant_id
    key = f"{tenant}:signed:{msg.message_id}"
    if services.document_store is not None and not idempotency.get(f"{key}:kept"):
        refs = [await services.document_store.put(tenant, load.id, kind="rate_confirmation_signed",
                                                  filename=a.filename, mime_type=a.mime_type,
                                                  content=a.content) for a in files]  # fmt: skip
        await _add_documents(ctx, load.id, refs)
        idempotency.put(f"{key}:kept", "kept")
    await asyncio.to_thread(
        services.events.add_event,
        tenant,
        load.id,
        "rate_con_signed",
        {"message_id": msg.message_id, "files": [a.filename for a in files]},
        dedupe_key=f"rate_con_signed:{load.id}:{msg.message_id}",
    )
    if not idempotency.get(key):
        carrier = load.carrier.label() if load.carrier else msg.sender
        shown = ", ".join(a.filename for a in files)
        text = (f"✍️ Load {name}: {carrier} sent the rate confirmation back ({shown}). "
                "The load goes to dispatched.")  # fmt: skip
        await services.notifier.notice(text, load)
        idempotency.put(key, "sent")
    return {"load_id": load.id, "rate_con_signed": True}


async def _add_documents(ctx: TenderContext, load_id: str, refs: list[DocumentRef]) -> None:
    storage = ctx.providers.storage
    for _ in range(5):
        load = await storage.get(load_id)
        try:
            await storage.upsert(load.model_copy(update={"documents": [*load.documents, *refs]}),
                                 expected_version=load.version)  # fmt: skip
            return
        except ConflictError:
            continue
    raise ConflictError(f"load {load_id} kept changing; documents were not added")


async def offer_kept(
    ctx: TenderContext,
    services: InboundServices,
    idempotency: IdempotencyStore,
    load: Load,
    offer: Offer,
    *,
    notify: bool = True,
) -> None:
    """Wake the load's run and tell its dispatcher (`notify`), each once per offer."""
    tenant = ctx.config.tenant_id
    await asyncio.to_thread(
        services.events.add_event,
        tenant,
        load.id,
        "offer",
        {"offer_id": offer.id},
        dedupe_key=f"offer:{offer.id}",
    )
    key = f"{tenant}:offer:{offer.id}"
    if not notify or idempotency.get(key):
        return
    await services.notifier.notice(offers.offer_notice(load, offer), load)
    idempotency.put(key, "sent")
