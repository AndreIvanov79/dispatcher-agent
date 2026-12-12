"""Inbound tender flow, the parts that do not depend on the agent runtime.

    email → extract → (brokered tender?) → the load's own run (lifecycle_graph):
    price → shipper_desk agent → (accepted?) → loadboard agent → wait for offers
    → vet → negotiation agent → (booked?) → wait for the signed rate con → dispatched

Deterministic steps live here. `tender_graph` wires them into one LangGraph graph;
the agent runtimes differ only in how an agent talks to its model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dispatch.config import OcrSettings, TenantConfig
from dispatch.domain import Direction, Load, LoadStatus, SourceRef, transition
from dispatch.domain.repeats import merge_repeat, same_shipment
from dispatch.extraction import ExtractedLoad, is_complete, run_template_parsers, to_load
from dispatch.extraction.attachments import (
    DocumentText,
    ModelInput,
    documents,
    model_input,
    reads_images,
    render_message,
)
from dispatch.ports.mail import MailMessage
from dispatch.ports.storage import LoadQuery
from dispatch.pricing import price_load
from dispatch.registry import Providers

if TYPE_CHECKING:
    from dispatch.extraction.ocr import OcrEngine

TenderDecision = Literal["accepted", "declined", "undecided"]
LlmExtractor = Callable[[str | ModelInput], Awaitable[ExtractedLoad]]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    prompt: str
    tools: tuple[str, ...]
    max_model_calls: int = 12
    max_tool_calls: int = 20


SHIPPER_DESK = AgentSpec(
    "shipper_desk",
    "shipper_desk",
    ("get_load", "get_price", "accept_tender", "decline_tender"),
)
LOADBOARD = AgentSpec(
    "loadboard", "loadboard", ("get_load", "get_price", "post_load", "update_posting")
)
NEGOTIATION = AgentSpec(
    "negotiation",
    "negotiation",
    ("get_load", "get_price", "list_offers", "counter_offer", "book_carrier"),
)
EXTRACTION_MAX_MODEL_CALLS = 3


@dataclass
class TenderContext:
    config: TenantConfig
    providers: Providers
    prefer_llm: bool = False  # skip template parsers (exercises LLM extraction)
    ocr: OcrEngine | None = None  # default: the engine in config.ocr, loaded on first use

    @property
    def ocr_source(self) -> OcrEngine | OcrSettings:
        return self.ocr or self.config.ocr


def render_email(msg: MailMessage) -> str:
    return render_message(msg)


async def extract(
    ctx: TenderContext, msg: MailMessage, llm: LlmExtractor
) -> dict[str, str | bool | list[str]]:
    """Email → stored load in status PARSED. Template parsers first, the LLM otherwise.
    A shipment already stored (a resent or revised tender) is not stored twice: the
    result names that load and carries `repeat_changes` (see domain.repeats)."""
    repo = ctx.providers.storage
    existing = await repo.find(LoadQuery(source_message_id=msg.message_id, limit=1))
    if existing:  # the same email delivered twice must not create a second load
        return {"load_id": existing[0].id, "extraction_source": "existing"}

    docs = documents(msg)
    parsed = None if ctx.prefer_llm else _template(msg.body_text, docs)
    if parsed and is_complete(parsed[1]):
        source, extracted = f"template:{parsed[0]}", parsed[1]
    else:
        data = await model_input(msg, reads_images=reads_images(llm), ocr=ctx.ocr_source)
        source, extracted = "llm", await llm(data)

    load = to_load(
        extracted,
        tenant_id=ctx.config.tenant_id,
        source=SourceRef(
            channel="email",
            message_id=msg.message_id,
            thread_id=msg.thread_id,
            sender=msg.sender,
            subject=msg.subject,
            received_at=msg.received_at,
        ),
    )
    values: dict[str, str | bool | list[str]] = {
        "document_type": extracted.document_type,
        "extraction_source": source,
    }
    earlier = await _same_shipment(ctx, load)
    if earlier is not None:
        repeat = merge_repeat(earlier, load)
        if repeat.updated:
            await repo.upsert(repeat.load, expected_version=earlier.version)
        return {**values, "load_id": earlier.id, "repeat_changes": repeat.changes,
                "repeat_updated": repeat.updated}  # fmt: skip
    stored = await repo.upsert(transition(load, LoadStatus.PARSED))
    return {**values, "load_id": stored.id}


async def _same_shipment(ctx: TenderContext, load: Load) -> Load | None:
    if not load.refs.shipment_id:
        return None
    found = await ctx.providers.storage.find(LoadQuery(shipment_id=load.refs.shipment_id))
    return next(
        (s for s in sorted(found, key=lambda s: s.created_at) if same_shipment(s, load)), None
    )


def _template(body: str, docs: list[DocumentText]) -> tuple[str, ExtractedLoad] | None:
    """A known sender's template in the body or in an attached document."""
    for text in (body, *(d.text for d in docs if d.text)):
        if found := run_template_parsers(text):
            return found
    return None


async def is_open_tender(ctx: TenderContext, load_id: str) -> bool:
    load = await ctx.providers.storage.get(load_id)
    return load.direction is Direction.BROKERED and load.status is LoadStatus.PARSED


async def price(ctx: TenderContext, load_id: str) -> None:
    """The price recommendation (see domain.pricing), kept on the load; its target buy
    becomes the load's buy rate. A parsed tender becomes priced; an undecided one asked
    to decide again is priced afresh (the market moves)."""
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    if load.status not in (LoadStatus.PARSED, LoadStatus.PRICED):
        return
    recommendation = await price_load(ctx.providers, ctx.config.pricing, load)
    rates = load.rates
    if recommendation.target_buy is not None:
        rates = rates.model_copy(update={"buy_rate": recommendation.target_buy})
    priced = load.model_copy(update={"pricing": recommendation, "rates": rates})
    if priced.status is LoadStatus.PARSED:
        priced = transition(priced, LoadStatus.PRICED)
    await repo.upsert(priced, expected_version=load.version)


async def tender_decision(ctx: TenderContext, load_id: str) -> TenderDecision:
    status = (await ctx.providers.storage.get(load_id)).status
    if status is LoadStatus.TENDER_ACCEPTED:
        return "accepted"
    if status is LoadStatus.TENDER_DECLINED:
        return "declined"
    return "undecided"


def desk_task(load_id: str) -> str:
    return f"Review the tender for load {load_id} and accept or decline it."


def post_task(load_id: str) -> str:
    return f"Post load {load_id} to the load boards."


def negotiation_task(load_id: str) -> str:
    return (f"A carrier's offer came in on load {load_id}. Book a carrier, counter an offer, "
            "or wait for more offers.")  # fmt: skip


async def mark_dispatched(ctx: TenderContext, load_id: str) -> bool:
    """A booked load whose carrier signed (or a dispatcher said so) is dispatched.
    Returns whether it changed now."""
    repo = ctx.providers.storage
    load = await repo.get(load_id)
    if load.status is not LoadStatus.BOOKED:
        return False
    await repo.upsert(transition(load, LoadStatus.DISPATCHED), expected_version=load.version)
    return True
