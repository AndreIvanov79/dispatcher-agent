"""Tool catalog: the actions agents can take, implemented over ports."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Annotated, Any

from pydantic import Field

from dispatch.config import TenantConfig
from dispatch.domain import EquipmentType, Load, LoadPosting, LoadStatus, transition
from dispatch.domain.status import ON_THE_BOARDS
from dispatch.infra.idempotency import Outbox
from dispatch.ports.base import Capability, ConflictError, NotFoundError
from dispatch.ports.base import Port as P
from dispatch.ports.loadboard import PostingRequest, SearchCriteria
from dispatch.ports.mail import OutgoingMail
from dispatch.ports.messaging import Recipient
from dispatch.ports.rates import lane_for_load
from dispatch.postings import board_name, change_rate, live, take_down
from dispatch.pricing import price_load
from dispatch.registry import Providers
from dispatch.tools.base import PolicyArgsFn, Tool, ToolFn, make_tool
from dispatch.tools.replies import accept_text, decline_text
from dispatch.tools.summaries import load_summary, price_summary, to_json

log = logging.getLogger(__name__)

LoadId = Annotated[str, Field(description="Load id, e.g. ld_0123abcd")]


@dataclass(frozen=True)
class ToolEnv:
    """What tools are built over: providers, the tenant config and the outbox for
    the external actions a tool takes besides its own call."""

    providers: Providers
    config: TenantConfig
    outbox: Outbox


@dataclass(frozen=True)
class ToolSpec:
    name: str
    capability: Capability
    external: bool
    make: Callable[[ToolEnv], ToolFn]
    policy_args: Callable[[ToolEnv], PolicyArgsFn] | None = None


def _make_get_load(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def get_load(load_id: LoadId) -> str:
        """Return a summary of a load: status, lane, stops with appointment times,
        equipment, rates, references, tender response deadline and postings."""
        return to_json(load_summary(await providers.storage.get(load_id)))

    return get_load


def _make_get_market_rate(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def get_market_rate(load_id: LoadId) -> str:
        """Look up the current market rate for the load's lane and equipment:
        rate per mile, low/average/high totals in USD, and miles."""
        load = await providers.storage.get(load_id)
        rates = providers.first(P.RATES, Capability.MARKET_RATE)
        return to_json((await rates.get_market_rate(lane_for_load(load))).model_dump(mode="json"))

    return get_market_rate


def _make_get_price(env: ToolEnv) -> ToolFn:
    providers, config = env.providers, env.config

    async def get_price(load_id: LoadId) -> str:
        """Return the price check of a brokered load: road miles, the market low, average
        and high, what we paid carriers on the lane lately, the expected carrier cost, the
        target and maximum carrier rate, the expected margin, and a recommendation
        (accept, decline or review) with its reasons."""
        load = await providers.storage.get(load_id)
        price = load.pricing or await price_load(providers, config.pricing, load)
        return to_json(price_summary(load, price))

    return get_price


def _load_id_of(args: Mapping[str, Any]) -> str | None:
    value = args.get("load_id")
    return value if isinstance(value, str) and value else None


def _tender_policy_args(env: ToolEnv) -> PolicyArgsFn:
    """`price_decision` and `margin_pct` of the load's price check, so a policy can,
    say, accept by itself what the price check recommends."""

    async def fields(args: Mapping[str, Any]) -> dict[str, Any]:
        load_id = _load_id_of(args)
        try:
            price = (await env.providers.storage.get(load_id)).pricing if load_id else None
        except NotFoundError:
            return {}
        if price is None:
            return {}
        margin = float(price.margin_pct) if price.margin_pct is not None else None
        return {"price_decision": price.decision, "margin_pct": margin}

    return fields


def _post_policy_args(env: ToolEnv) -> PolicyArgsFn:
    """The offered rate against the price check: `rate_to_target` and
    `rate_to_max_buy` (1.0 = equal), e.g. to deny posting above the max buy."""

    async def fields(args: Mapping[str, Any]) -> dict[str, Any]:
        load_id = _load_id_of(args)
        try:
            price = (await env.providers.storage.get(load_id)).pricing if load_id else None
            rate = Decimal(str(args.get("rate")))
        except (NotFoundError, ArithmeticError):
            return {}
        if price is None:
            return {}
        found: dict[str, Any] = {}
        for name, base in (
            ("rate_to_target", price.target_buy),
            ("rate_to_max_buy", price.max_buy),
        ):
            if base:
                found[name] = round(float(rate / base), 3)
        return found

    return fields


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


def _make_accept_tender(env: ToolEnv) -> ToolFn:
    providers, config = env.providers, env.config

    async def accept_tender(
        load_id: LoadId,
        note: Annotated[
            str | None, Field(description="Optional sentence added to the reply")
        ] = None,
    ) -> str:
        """Accept the shipper's load tender. Only valid for loads in status 'priced'.
        Marks the load as tender_accepted and replies to the shipper (EDI 990 or email)."""
        load = await providers.storage.get(load_id)
        stored = load
        if load.status is not LoadStatus.TENDER_ACCEPTED:  # a retry after a failed reply
            stored = await providers.storage.upsert(
                transition(load, LoadStatus.TENDER_ACCEPTED), expected_version=load.version
            )
        text = accept_text(load, note)
        reply = await env.outbox.once(
            env.outbox.key(load_id, "tender_reply"),
            "tender_reply",
            lambda: _reply_to_tender(providers, config, stored, accept=True, text=text),
            load_id=load_id,
        )
        return to_json({"load_id": load_id, "status": stored.status.value, "reply": reply})

    return accept_tender


def _make_decline_tender(env: ToolEnv) -> ToolFn:
    providers, config = env.providers, env.config

    async def decline_tender(
        load_id: LoadId,
        reason: Annotated[str, Field(description="Short reason given to the shipper")],
    ) -> str:
        """Decline the shipper's load tender with a short reason. Only valid for loads
        in status 'priced'. Marks the load as tender_declined and replies to the shipper."""
        load = await providers.storage.get(load_id)
        stored = load
        if load.status is not LoadStatus.TENDER_DECLINED:  # a retry after a failed reply
            stored = await providers.storage.upsert(
                transition(load, LoadStatus.TENDER_DECLINED), expected_version=load.version
            )
        text = decline_text(load, reason)
        reply = await env.outbox.once(
            env.outbox.key(load_id, "tender_reply"),
            "tender_reply",
            lambda: _reply_to_tender(providers, config, stored, accept=False, text=text),
            load_id=load_id,
        )
        return to_json({"load_id": load_id, "status": stored.status.value, "reply": reply})

    return decline_tender


def _make_post_load(env: ToolEnv) -> ToolFn:
    providers, config = env.providers, env.config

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
        already = {p.board for p in live(load)}
        boards = [b for b in boards if board_name(b) not in already]
        if not boards:  # posting again would put a second copy on the board
            raise ValueError(
                f"already live on {', '.join(sorted(already))}: change the rate with update_posting"
            )
        if load.status not in ON_THE_BOARDS:
            transition(load, LoadStatus.POSTED)  # check before posting anywhere
        postings = [await board.post_load(request) for board in boards]
        updated = await _record_postings(providers, load_id, postings)
        return to_json(
            {
                "load_id": load_id,
                "status": updated.status.value,
                "postings": [p.model_dump(mode="json") for p in postings],
            }
        )

    return post_load


def _make_update_posting(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def update_posting(
        load_id: LoadId,
        rate: Annotated[float, Field(description="New all-in rate in USD offered to carriers")],
    ) -> str:
        """Change the rate of the load's live postings on the load boards. For a load
        that is already posted, use this instead of post_load."""
        load = await providers.storage.get(load_id)
        if not live(load):
            raise ValueError("the load has no live postings; post it with post_load")
        done = await change_rate(providers, load, Decimal(str(rate)))
        if not done.changed:
            raise ValueError("no posting was changed: " + "; ".join(done.problems))
        return to_json(
            {
                "load_id": load_id,
                "updated": [p.model_dump(mode="json") for p in done.changed],
                "problems": done.problems,
            }
        )

    return update_posting


def _make_remove_postings(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def remove_postings(load_id: LoadId) -> str:
        """Take all of the load's postings off the load boards (for example once a
        carrier is booked)."""
        load = await providers.storage.get(load_id)
        done = await take_down(providers, load)
        return to_json(
            {
                "load_id": load_id,
                "removed": [f"{p.board} {p.posting_id}" for p in done.changed],
                "problems": done.problems,
            }
        )

    return remove_postings


async def _record_postings(providers: Providers, load_id: str, postings: list[LoadPosting]) -> Load:
    """Save postings that are live on the boards: a concurrent change to the load
    (a version conflict) must not lose them, so re-read and apply again."""
    for _ in range(5):
        current = await providers.storage.get(load_id)
        updated = (
            current if current.status in ON_THE_BOARDS else transition(current, LoadStatus.POSTED)
        )
        updated = updated.model_copy(update={"postings": [*current.postings, *postings]})
        try:
            return await providers.storage.upsert(updated, expected_version=current.version)
        except ConflictError:
            continue
    raise ConflictError(f"load {load_id} kept changing; postings {postings} were not saved")


def _make_search_loads(env: ToolEnv) -> ToolFn:
    providers = env.providers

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


def _make_vet_carrier(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def vet_carrier(mc_number: Annotated[str, Field(description="Carrier MC number")]) -> str:
        """Vet a carrier by MC number: operating authority, insurance, safety and fraud
        signals. Returns a verdict (pass, warn or fail) with reasons."""
        vetting = providers.first(P.VETTING, Capability.CARRIER_VET)
        return to_json((await vetting.vet(mc_number=mc_number)).model_dump(mode="json"))

    return vet_carrier


def _make_send_message(env: ToolEnv) -> ToolFn:
    providers = env.providers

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
        ToolSpec("get_price", Capability.LOADS_READ, False, _make_get_price),
        ToolSpec(
            "accept_tender", Capability.LOADS_WRITE, True, _make_accept_tender, _tender_policy_args
        ),
        ToolSpec(
            "decline_tender",
            Capability.LOADS_WRITE,
            True,
            _make_decline_tender,
            _tender_policy_args,
        ),
        ToolSpec("post_load", Capability.POST_LOAD, True, _make_post_load, _post_policy_args),
        ToolSpec(
            "update_posting",
            Capability.UPDATE_POSTING,
            True,
            _make_update_posting,
            _post_policy_args,
        ),
        ToolSpec("remove_postings", Capability.REMOVE_POSTING, True, _make_remove_postings),
        ToolSpec("search_loads", Capability.SEARCH_LOADS, False, _make_search_loads),
        ToolSpec("vet_carrier", Capability.CARRIER_VET, False, _make_vet_carrier),
        ToolSpec("send_message", Capability.SEND_MESSAGE, True, _make_send_message),
    )
}


def available_tool_names(providers: Providers) -> list[str]:
    caps = providers.capabilities()
    return [name for name, spec in TOOL_SPECS.items() if spec.capability in caps]


def build_tools(
    providers: Providers,
    config: TenantConfig,
    names: Iterable[str],
    *,
    outbox: Outbox | None = None,
) -> list[Tool]:
    """Tools in the given order, skipping those no configured provider can serve."""
    env = ToolEnv(providers, config, outbox or Outbox(tenant_id=config.tenant_id))
    caps = providers.capabilities()
    tools: list[Tool] = []
    for name in names:
        spec = TOOL_SPECS[name]
        if spec.capability not in caps:
            log.info("tool %s skipped: no provider offers %s", name, spec.capability)
            continue
        tools.append(
            make_tool(
                spec.make(env),
                capability=spec.capability,
                external=spec.external,
                policy_args=spec.policy_args(env) if spec.policy_args else None,
            )
        )
    return tools
