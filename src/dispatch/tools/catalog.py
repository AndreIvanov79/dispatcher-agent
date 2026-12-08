"""Tool catalog: the actions agents can take, implemented over ports."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import Field

from dispatch.config import TenantConfig
from dispatch.domain import EquipmentType, Load, LoadStatus, transition
from dispatch.ports.base import Capability
from dispatch.ports.base import Port as P
from dispatch.ports.loadboard import PostingRequest, SearchCriteria
from dispatch.ports.mail import OutgoingMail
from dispatch.ports.messaging import Recipient
from dispatch.ports.rates import lane_for_load
from dispatch.registry import Providers
from dispatch.tools.base import Tool, ToolFn, make_tool
from dispatch.tools.summaries import load_summary, to_json

log = logging.getLogger(__name__)

LoadId = Annotated[str, Field(description="Load id, e.g. ld_0123abcd")]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    capability: Capability
    external: bool
    make: Callable[[Providers, TenantConfig], ToolFn]


def _make_get_load(providers: Providers, _: TenantConfig) -> ToolFn:
    async def get_load(load_id: LoadId) -> str:
        """Return a summary of a load: status, lane, stops with appointment times,
        equipment, rates, references, tender response deadline and postings."""
        return to_json(load_summary(await providers.storage.get(load_id)))

    return get_load


def _make_get_market_rate(providers: Providers, _: TenantConfig) -> ToolFn:
    async def get_market_rate(load_id: LoadId) -> str:
        """Look up the current market rate for the load's lane and equipment:
        rate per mile, low/average/high totals in USD, and miles."""
        load = await providers.storage.get(load_id)
        rates = providers.first(P.RATES, Capability.MARKET_RATE)
        return to_json((await rates.get_market_rate(lane_for_load(load))).model_dump(mode="json"))

    return get_market_rate


async def _reply_to_tender(
    providers: Providers, config: TenantConfig, load: Load, *, accept: bool, text: str
) -> str:
    source = load.source
    if source and source.channel == "edi" and providers.with_capability(P.EDI, Capability.EDI_990):
        edi = providers.first(P.EDI, Capability.EDI_990)
        ack = await edi.send_990(load.id, accept=accept, reason=None if accept else text)
        return f"EDI 990 sent ({ack.control_number})"
    if source and source.sender and providers.with_capability(P.MAIL, Capability.MAIL_SEND):
        mail = providers.first(P.MAIL, Capability.MAIL_SEND)
        message_id = await mail.send(
            OutgoingMail(
                to=[source.sender],
                subject=f"Re: {source.subject or 'Load tender ' + (load.refs.shipment_id or '')}",
                body_text=f"{text}\n\n{config.company.name}",
                in_reply_to=source.message_id,
            )
        )
        return f"email reply sent ({message_id})"
    return "no reply channel configured; tell the dispatcher to answer the shipper manually"


def _make_accept_tender(providers: Providers, config: TenantConfig) -> ToolFn:
    async def accept_tender(
        load_id: LoadId,
        note: Annotated[
            str | None, Field(description="Optional sentence added to the reply")
        ] = None,
    ) -> str:
        """Accept the shipper's load tender. Only valid for loads in status 'priced'.
        Marks the load as tender_accepted and replies to the shipper (EDI 990 or email)."""
        load = await providers.storage.get(load_id)
        stored = await providers.storage.upsert(
            transition(load, LoadStatus.TENDER_ACCEPTED), expected_version=load.version
        )
        text = f"We accept load tender {load.refs.shipment_id or load.id} ({load.lane()})."
        if note:
            text += f" {note}"
        reply = await _reply_to_tender(providers, config, stored, accept=True, text=text)
        return to_json({"load_id": load_id, "status": stored.status.value, "reply": reply})

    return accept_tender


def _make_decline_tender(providers: Providers, config: TenantConfig) -> ToolFn:
    async def decline_tender(
        load_id: LoadId,
        reason: Annotated[str, Field(description="Short reason given to the shipper")],
    ) -> str:
        """Decline the shipper's load tender with a short reason. Only valid for loads
        in status 'priced'. Marks the load as tender_declined and replies to the shipper."""
        load = await providers.storage.get(load_id)
        stored = await providers.storage.upsert(
            transition(load, LoadStatus.TENDER_DECLINED), expected_version=load.version
        )
        text = f"We decline load tender {load.refs.shipment_id or load.id}: {reason}"
        reply = await _reply_to_tender(providers, config, stored, accept=False, text=text)
        return to_json({"load_id": load_id, "status": stored.status.value, "reply": reply})

    return decline_tender


def _make_post_load(providers: Providers, config: TenantConfig) -> ToolFn:
    async def post_load(
        load_id: LoadId,
        rate: Annotated[float, Field(description="All-in rate in USD offered to carriers")],
        comments: Annotated[
            str | None, Field(description="Only what a carrier must know before calling")
        ] = None,
    ) -> str:
        """Post the load to every configured load board at the given all-in rate.
        Valid after the tender is accepted, or to repost a load that is already posted."""
        load = await providers.storage.get(load_id)
        origin, dest = load.origin, load.destination
        if not (origin and dest and load.equipment and origin.appointment):
            raise ValueError("load needs origin, destination, equipment and a pickup appointment")
        request = PostingRequest(
            load_id=load.id,
            pickup_date=origin.appointment.start.date(),
            pickup_hours=origin.appointment.start.strftime("%H:%M"),
            origin=origin.facility.address.short(),
            destination=dest.facility.address.short(),
            drop_off_hours=dest.appointment.start.strftime("%H:%M") if dest.appointment else None,
            equipment=load.equipment,
            length_ft=load.equipment_length_ft,
            weight_lbs=load.weight_lbs,
            rate=Decimal(str(rate)),
            reference_id=load.refs.shipment_id,
            commodity=load.commodity,
            contact=config.company.contact,
            comments=comments,
        )
        boards = providers.with_capability(P.LOADBOARD, Capability.POST_LOAD)
        updated = load if load.status is LoadStatus.POSTED else transition(load, LoadStatus.POSTED)
        postings = [await board.post_load(request) for board in boards]
        updated = updated.model_copy(update={"postings": [*load.postings, *postings]})
        await providers.storage.upsert(updated, expected_version=load.version)
        return to_json(
            {
                "load_id": load_id,
                "status": updated.status.value,
                "postings": [p.model_dump(mode="json") for p in postings],
            }
        )

    return post_load


def _make_search_loads(providers: Providers, _: TenantConfig) -> ToolFn:
    async def search_loads(
        origin_state: Annotated[str, Field(description="Two-letter state code")],
        equipment: EquipmentType,
        pickup_date: date,
        origin_city: str | None = None,
        destination_states: list[str] | None = None,
    ) -> str:
        """Search load boards for available loads (carrier side): by origin state and
        optional city, equipment type, pickup date and preferred destination states."""
        criteria = SearchCriteria(
            origin_state=origin_state,
            origin_city=origin_city,
            destination_states=destination_states or [],
            equipment=equipment,
            pickup_date=pickup_date,
        )
        boards = providers.with_capability(P.LOADBOARD, Capability.SEARCH_LOADS)
        matches = [m for b in boards for m in await b.search_loads(criteria)]
        return to_json([m.model_dump(mode="json") for m in matches])

    return search_loads


def _make_vet_carrier(providers: Providers, _: TenantConfig) -> ToolFn:
    async def vet_carrier(mc_number: Annotated[str, Field(description="Carrier MC number")]) -> str:
        """Vet a carrier by MC number: operating authority, insurance, safety and fraud
        signals. Returns a verdict (pass, warn or fail) with reasons."""
        vetting = providers.first(P.VETTING, Capability.CARRIER_VET)
        return to_json((await vetting.vet(mc_number=mc_number)).model_dump(mode="json"))

    return vet_carrier


def _make_send_message(providers: Providers, _: TenantConfig) -> ToolFn:
    async def send_message(
        channel: Annotated[str, Field(description="'telegram', 'sms' or 'whatsapp'")],
        address: Annotated[str, Field(description="Chat id or phone number")],
        text: str,
    ) -> str:
        """Send a chat or SMS message to a driver, carrier or customer contact."""
        messenger = providers.first(P.MESSAGING, Capability.SEND_MESSAGE)
        sent = await messenger.send(Recipient(channel=channel, address=address), text)
        return to_json(sent.model_dump(mode="json"))

    return send_message


TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("get_load", Capability.LOADS_READ, False, _make_get_load),
        ToolSpec("get_market_rate", Capability.MARKET_RATE, False, _make_get_market_rate),
        ToolSpec("accept_tender", Capability.LOADS_WRITE, True, _make_accept_tender),
        ToolSpec("decline_tender", Capability.LOADS_WRITE, True, _make_decline_tender),
        ToolSpec("post_load", Capability.POST_LOAD, True, _make_post_load),
        ToolSpec("search_loads", Capability.SEARCH_LOADS, False, _make_search_loads),
        ToolSpec("vet_carrier", Capability.CARRIER_VET, False, _make_vet_carrier),
        ToolSpec("send_message", Capability.SEND_MESSAGE, True, _make_send_message),
    )
}


def available_tool_names(providers: Providers) -> list[str]:
    caps = providers.capabilities()
    return [name for name, spec in TOOL_SPECS.items() if spec.capability in caps]


def build_tools(providers: Providers, config: TenantConfig, names: Iterable[str]) -> list[Tool]:
    """Tools in the given order, skipping those no configured provider can serve."""
    caps = providers.capabilities()
    tools: list[Tool] = []
    for name in names:
        spec = TOOL_SPECS[name]
        if spec.capability not in caps:
            log.info("tool %s skipped: no provider offers %s", name, spec.capability)
            continue
        fn = spec.make(providers, config)
        tools.append(make_tool(fn, capability=spec.capability, external=spec.external))
    return tools
