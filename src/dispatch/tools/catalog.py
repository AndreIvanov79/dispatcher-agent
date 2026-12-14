"""Tool catalog: the actions agents can take, implemented over ports."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from dispatch.adapters.documents.pdf import PdfDocuments
from dispatch.availability import Availabilities
from dispatch.config import TenantConfig
from dispatch.domain import (
    BookedCarrier,
    EquipmentType,
    Load,
    LoadPosting,
    LoadStatus,
    Offer,
    VettingVerdict,
    transition,
)
from dispatch.domain.models import utcnow
from dispatch.domain.status import ON_THE_BOARDS
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.idempotency import Outbox
from dispatch.infra.mail_links import MailLinks
from dispatch.ports.base import Capability, ConflictError, NotFoundError
from dispatch.ports.base import Port as P
from dispatch.ports.documents import DocumentRenderer
from dispatch.ports.loadboard import PostingRequest, SearchCriteria
from dispatch.ports.mail import Attachment, MailProvider, OutgoingMail
from dispatch.ports.messaging import Recipient
from dispatch.ports.rates import lane_for_load
from dispatch.postings import board_name, change_rate, live, take_down
from dispatch.pricing import price_load
from dispatch.registry import Providers
from dispatch.tools.base import PolicyArgsFn, Tool, ToolFn, make_tool
from dispatch.tools.replies import (
    accept_text,
    counter_subject,
    counter_text,
    decline_text,
    rate_con_subject,
    rate_con_text,
)
from dispatch.tools.summaries import load_summary, offers_summary, price_summary, to_json
from dispatch.truck_dispatch import Shortlist, agent_view

log = logging.getLogger(__name__)

LoadId = Annotated[str, Field(description="Load id, e.g. ld_0123abcd")]


@dataclass(frozen=True)
class ToolEnv:
    """What tools are built over: providers, the tenant config and the outbox for
    the external actions a tool takes besides its own call; where documents are kept,
    mail about loads is remembered and trucks marked free are kept (None: not kept)."""

    providers: Providers
    config: TenantConfig
    outbox: Outbox
    document_store: LocalDocumentStore | None = None
    renderer: DocumentRenderer | None = None
    mail_links: MailLinks | None = None
    availabilities: Availabilities | None = None

    def render(self) -> DocumentRenderer:
        if self.renderer is not None:
            return self.renderer
        company = self.config.company.model_dump()
        return PdfDocuments(tenant_id=self.config.tenant_id, company=company)

    def message_id(self, local: str) -> str:
        """A stable Message-ID: a resend is recognizable, answers find the load."""
        domain = (self.config.company.email or "").rpartition("@")[2] or "dispatch.invalid"
        return f"<{local}@{domain}>"

    async def link_mail(self, message_id: str, load_id: str, purpose: str) -> None:
        if self.mail_links is not None:
            links, tenant = self.mail_links, self.config.tenant_id
            await asyncio.to_thread(links.link_mail, tenant, message_id, load_id, purpose)

    async def send_linked(
        self, mail_send: MailProvider, mail: OutgoingMail, load_id: str, purpose: str
    ) -> str:
        """Send mail about a load; answers find the load by our Message-ID (linked
        before sending) and by the one it went out with, if the mailbox replaced it."""
        used = await mail_send.send(mail)
        if used and used != mail.message_id:
            await self.link_mail(used, load_id, purpose)
        return used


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


# --- carriers' offers --------------------------------------------------------------------

OfferId = Annotated[str, Field(description="Offer id from list_offers, e.g. of_0123abcd")]


def _offer(load: Load, offer_id: str) -> Offer:
    found = next((o for o in load.offers if o.id == offer_id), None)
    if found is None:
        raise ValueError(f"load {load.id} has no offer {offer_id}; call list_offers")
    return found


async def _save(providers: Providers, load_id: str, change: Callable[[Load], Load]) -> Load:
    """Apply a change to the stored load, again on a fresh copy after a conflict."""
    for _ in range(5):
        load = await providers.storage.get(load_id)
        try:
            return await providers.storage.upsert(change(load), expected_version=load.version)
        except ConflictError:
            continue
    raise ConflictError(f"load {load_id} kept changing; the change was not saved")


def _make_list_offers(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def list_offers(load_id: LoadId) -> str:
        """The carriers' offers on the load, cheapest first: the amount, the carrier with
        its MC/DOT, the vetting verdict with reasons, `we_countered` (our latest counter
        to this carrier, if any) and `can_email` (a counter-offer goes by email). Also
        the booked carrier, once there is one."""
        return to_json(offers_summary(await providers.storage.get(load_id)))

    return list_offers


def _make_counter_offer(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def counter_offer(
        load_id: LoadId,
        offer_id: OfferId,
        amount: Annotated[float, Field(description="Our all-in rate in USD for the carrier")],
        note: Annotated[
            str | None, Field(description="Optional sentence added to the email")
        ] = None,
    ) -> str:
        """Answer a carrier's offer with a lower all-in rate, by email to the address the
        offer came from. The carrier's reply comes back as a new offer on the load."""
        load = await providers.storage.get(load_id)
        offer = _offer(load, offer_id)
        rate = Decimal(str(amount)).quantize(Decimal("0.01"))
        if load.carrier is not None:
            raise ValueError(f"the load is booked with {load.carrier.label()}")
        if offer.contact_email is None:
            raise ValueError(f"no email for {offer.carrier()}: a dispatcher counters by phone")
        if rate <= 0 or rate >= offer.amount:
            raise ValueError(f"a counter-offer is below their ${offer.amount:,.2f} and above 0")
        mail_send = providers.first(P.MAIL, Capability.MAIL_SEND)
        message_id = env.message_id(f"counter.{offer.id}.{int(rate * 100)}")
        mail = OutgoingMail(
            to=[offer.contact_email],
            subject=counter_subject(load),
            body_text=f"{counter_text(load, offer, rate, note)}\n\n{env.config.company.name}",
            in_reply_to=offer.message_id,
            message_id=message_id,
        )
        await env.link_mail(message_id, load_id, f"counter_offer:{offer.id}")

        async def send() -> str:
            purpose = f"counter_offer:{offer.id}"
            sent = await env.send_linked(mail_send, mail, load_id, purpose)
            return f"emailed to {offer.contact_email} ({sent})"

        sent = await env.outbox.once(
            env.outbox.key(load_id, f"counter:{offer.id}:{rate}"),
            "counter_offer", send, load_id=load_id,
        )  # fmt: skip

        def countered(current: Load) -> Load:
            offers = [o.model_copy(update={"countered": rate, "countered_at": utcnow()})
                      if o.id == offer.id else o for o in current.offers]  # fmt: skip
            return current.model_copy(update={"offers": offers})

        await _save(providers, load_id, countered)
        return to_json({"load_id": load_id, "offer_id": offer.id, "countered": rate,
                        "carrier": offer.carrier(), "email": sent})  # fmt: skip

    return counter_offer


def _book(load: Load, offer: Offer) -> Load:
    """The load booked with the offer's carrier at the offer's amount."""
    if offer.vetting is None:
        raise ValueError(f"{offer.carrier()} is not vetted yet")
    if offer.vetting.verdict is VettingVerdict.FAIL:
        reasons = "; ".join(offer.vetting.reasons) or "no reason given"
        raise ValueError(f"{offer.carrier()} failed vetting: {reasons}")
    booked = load
    if booked.status is LoadStatus.OFFERS:
        booked = transition(booked, LoadStatus.CARRIER_VETTED)
    booked = transition(booked, LoadStatus.BOOKED)
    carrier = BookedCarrier(
        offer_id=offer.id,
        name=offer.vetting.legal_name or offer.party_name,
        mc_number=offer.mc_number,
        dot_number=offer.dot_number,
        email=offer.contact_email,
        phone=offer.contact_phone,
        rate=offer.amount,
        vetting=offer.vetting,
    )
    rates = booked.rates.model_copy(update={"buy_rate": offer.amount})
    return booked.model_copy(update={"carrier": carrier, "rates": rates})


async def _rate_con(env: ToolEnv, load: Load) -> tuple[Load, Attachment]:
    """The rate confirmation, kept with the load once (a retry reuses it)."""
    store, tenant = env.document_store, env.config.tenant_id
    kept = next((d for d in load.documents if d.kind == "rate_confirmation"), None)
    if kept is not None and store is not None:
        content = await store.get(kept)
        return load, Attachment(filename=kept.filename, mime_type=kept.mime_type, content=content)
    doc = await env.render().render("rate_confirmation", load)
    if store is not None:
        ref = await store.put(tenant, load.id, kind="rate_confirmation", filename=doc.filename,
                              mime_type=doc.mime_type, content=doc.content)  # fmt: skip

        def kept_with(current: Load) -> Load:
            return current.model_copy(update={"documents": [*current.documents, ref]})

        load = await _save(env.providers, load.id, kept_with)
    return load, Attachment(filename=doc.filename, mime_type=doc.mime_type, content=doc.content)


def _make_book_carrier(env: ToolEnv) -> ToolFn:
    providers = env.providers

    async def book_carrier(load_id: LoadId, offer_id: OfferId) -> str:
        """Book the carrier of this offer at the offered amount: the load becomes booked,
        the rate confirmation is emailed to the carrier and the load comes off the load
        boards. To book at a lower rate, counter first and book the offer that answers."""
        load = await providers.storage.get(load_id)
        offer = _offer(load, offer_id)
        if load.carrier is not None and load.carrier.offer_id != offer.id:
            raise ValueError(f"the load is already booked with {load.carrier.label()}")
        if load.carrier is None:
            load = await providers.storage.upsert(_book(load, offer), expected_version=load.version)
        carrier = load.carrier
        assert carrier is not None
        load, pdf = await _rate_con(env, load)
        sent = "no email for the carrier: send them the rate confirmation by hand"
        if carrier.email and providers.with_capability(P.MAIL, Capability.MAIL_SEND):
            mail_send = providers.first(P.MAIL, Capability.MAIL_SEND)
            message_id = env.message_id(f"ratecon.{load.id}.{offer.id}")
            mail = OutgoingMail(
                to=[carrier.email],
                subject=rate_con_subject(load),
                body_text=f"{rate_con_text(load, carrier)}\n\n{env.config.company.name}",
                in_reply_to=offer.message_id,
                message_id=message_id,
                attachments=[pdf],
            )
            await env.link_mail(message_id, load.id, f"rate_confirmation:{offer.id}")

            async def send() -> str:
                purpose = f"rate_confirmation:{offer.id}"
                sent = await env.send_linked(mail_send, mail, load.id, purpose)
                return f"emailed to {carrier.email} ({sent})"

            sent = await env.outbox.once(
                env.outbox.key(load.id, f"rate_con:{offer.id}"),
                "rate_confirmation", send, load_id=load.id,
            )  # fmt: skip

        async def down() -> str:
            done = await take_down(providers, load)
            gone = [f"{p.board} {p.posting_id}" for p in done.changed]
            return "; ".join([", ".join(gone) or "none live", *done.problems])

        postings = await env.outbox.once(
            env.outbox.key(load.id, "postings_down"), "remove_postings", down, load_id=load.id
        )
        return to_json({"load_id": load.id, "status": load.status.value,
                        "carrier": carrier.label(), "rate": carrier.rate,
                        "rate_confirmation": sent, "postings_removed": postings})  # fmt: skip

    return book_carrier


def _offer_policy_args(env: ToolEnv) -> PolicyArgsFn:
    """The offer's carrier and money: `vetting_verdict` (pass, warn, fail or unvetted),
    `offer_amount`, and the amount at stake (the counter, else the offer) against the
    price check, `rate_to_target` and `rate_to_max_buy`."""

    async def fields(args: Mapping[str, Any]) -> dict[str, Any]:
        load_id = _load_id_of(args)
        try:
            load = await env.providers.storage.get(load_id or "")
            offer = _offer(load, str(args.get("offer_id")))
            amount = Decimal(str(args["amount"])) if "amount" in args else offer.amount
        except (NotFoundError, ValueError, ArithmeticError):
            return {}
        verdict = offer.vetting.verdict.value if offer.vetting else "unvetted"
        found: dict[str, Any] = {"vetting_verdict": verdict, "offer_amount": float(offer.amount)}
        price = load.pricing
        for name, base in (("rate_to_target", price.target_buy if price else None),
                           ("rate_to_max_buy", price.max_buy if price else None)):  # fmt: skip
            if base:
                found[name] = round(float(amount / base), 3)
        return found

    return fields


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


# --- a free truck's loads (the dispatch agent) -------------------------------------------

AvailabilityId = Annotated[str, Field(description="The free truck's id, e.g. av_0123abcd")]


class ShortlistPick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_id: str = Field(description="The load's match_id from list_candidates")
    why: str = Field(description="Why this load, in one short sentence for the dispatcher")


async def _looked_up(env: ToolEnv, availability_id: str) -> Shortlist:
    """The loads the code looked up for a truck marked free (kept with the mark)."""
    store = env.availabilities
    if store is None:
        raise ValueError("trucks marked free are not kept here")
    extra = await asyncio.to_thread(store.availability_extra, env.config.tenant_id,
                                    availability_id)  # fmt: skip
    if not extra.get("shortlist"):
        raise ValueError(f"no loads were looked up for {availability_id}")
    return Shortlist.model_validate(extra["shortlist"])


def _make_list_candidates(env: ToolEnv) -> ToolFn:
    async def list_candidates(availability_id: AvailabilityId) -> str:
        """The free truck, its limits and every load the boards gave for it, in no
        particular order. Each load: lane, pickup and delivery dates, equipment, length,
        weight, the posted rate, the broker with its MC and what its authority check
        found, empty miles to the pickup, loaded miles, what it pays and that per loaded
        mile and all-in (empty miles included), the market's $/mile, when the truck gets
        to the pickup and whether it makes the pickup and the delivery on the driver's
        hours, and for some the loads out of the delivery city (reloads). A fact that is
        missing was not worked out."""
        shortlist = await _looked_up(env, availability_id)
        return to_json(agent_view(shortlist, env.config.truck_dispatch.shortlist_size))

    return list_candidates


def _make_propose_shortlist(env: ToolEnv) -> ToolFn:
    async def propose_shortlist(
        availability_id: AvailabilityId,
        picks: Annotated[
            list[ShortlistPick],
            Field(description="Best first, at most `pick_up_to`; empty when no load fits"),
        ],
    ) -> str:
        """Your list for the dispatcher's card: the loads for this truck, best first,
        each with why. The bid on each is worked out by code. Call it once."""
        shortlist = await _looked_up(env, availability_id)
        size = env.config.truck_dispatch.shortlist_size
        known = {str(f["match_id"]) for f in shortlist.loads()}
        ids = [p.match_id for p in picks]
        if len(ids) > size:
            raise ValueError(f"at most {size} picks, got {len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError("a load is picked twice")
        if unknown := [i for i in ids if i not in known]:
            raise ValueError(f"no load {', '.join(unknown)} for {availability_id}; "
                             "use the match_id from list_candidates")  # fmt: skip
        if not ids:
            return "Proposed: no load for this truck."
        return "Proposed for the card: " + ", ".join(f"#{n} {i}" for n, i in
                                                     enumerate(ids, start=1)) + "."  # fmt: skip

    return propose_shortlist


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
        ToolSpec("list_offers", Capability.LOADS_READ, False, _make_list_offers),
        ToolSpec(
            "counter_offer", Capability.MAIL_SEND, True, _make_counter_offer, _offer_policy_args
        ),
        ToolSpec(
            "book_carrier", Capability.LOADS_WRITE, True, _make_book_carrier, _offer_policy_args
        ),
        ToolSpec("search_loads", Capability.SEARCH_LOADS, False, _make_search_loads),
        ToolSpec("vet_carrier", Capability.CARRIER_VET, False, _make_vet_carrier),
        ToolSpec("send_message", Capability.SEND_MESSAGE, True, _make_send_message),
        ToolSpec("list_candidates", Capability.LOADS_READ, False, _make_list_candidates),
        ToolSpec("propose_shortlist", Capability.LOADS_READ, False, _make_propose_shortlist),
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
    document_store: LocalDocumentStore | None = None,
    renderer: DocumentRenderer | None = None,
    mail_links: MailLinks | None = None,
    availabilities: Availabilities | None = None,
) -> list[Tool]:
    """Tools in the given order, skipping those no configured provider can serve."""
    env = ToolEnv(providers, config, outbox or Outbox(tenant_id=config.tenant_id),
                  document_store, renderer, mail_links, availabilities)  # fmt: skip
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
