"""Intake: what is this email, and does it carry a load?

Rules first (a template parser that recognizes the email settles it), the intake
model otherwise: one structured call, no tools, the same on both agent runtimes.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Literal

from pydantic import Field

from dispatch.extraction import run_template_parsers
from dispatch.extraction.attachments import ModelInput
from dispatch.extraction.schema import _Strict


class MailCategory(StrEnum):
    LOAD_TENDER = "load_tender"  # a shipper tenders a load to us: accept or decline
    LOAD_OFFER = "load_offer"  # a broker or board offers available freight
    RATE_CONFIRMATION = "rate_confirmation"  # a load already booked with us, confirmed
    LOAD_UPDATE = "load_update"  # a change or cancellation of a known load
    CARRIER_MESSAGE = "carrier_message"  # a carrier or driver writes about capacity or a load
    OTHER = "other"  # invoices, newsletters, internal mail, spam


LOAD_CATEGORIES = frozenset(
    {MailCategory.LOAD_TENDER, MailCategory.LOAD_OFFER, MailCategory.RATE_CONFIRMATION}
)


class Triage(_Strict):
    category: MailCategory
    confidence: Literal["high", "medium", "low"]
    reason: str = Field(description="One short sentence: why this category")
    shipment_ids: list[str] = Field(
        description="Load, shipment or PO numbers the email refers to, as written"
    )

    @property
    def carries_load(self) -> bool:
        return self.category in LOAD_CATEGORIES


LlmTriager = Callable[[str | ModelInput], Awaitable[Triage]]


def triage_by_rules(body: str) -> tuple[Triage, str] | None:
    """A known sender's template settles it without a model call: (result, source)."""
    parsed = run_template_parsers(body)
    if parsed is None or parsed[1].document_type == "other":
        return None
    name, extracted = parsed
    result = Triage(
        category=MailCategory(extracted.document_type),
        confidence="high",
        reason=f"recognized by the {name} template",
        shipment_ids=[extracted.shipment_id] if extracted.shipment_id else [],
    )
    return result, f"template:{name}"


async def triage(
    data: str | ModelInput | Callable[[], Awaitable[str | ModelInput]], body: str, llm: LlmTriager
) -> tuple[Triage, str]:
    """Classify an email. `data` is what the model reads (headers, body, attachment
    text, maybe images), or a coroutine function building it only when the template
    rules do not settle it; `body` is the plain body for the template parsers.
    Returns (result, source)."""
    if ruled := triage_by_rules(body):
        return ruled
    if callable(data):
        data = await data()
    return await llm(data), "llm"
