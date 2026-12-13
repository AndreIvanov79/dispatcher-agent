"""Vetting the carriers behind offers, countering, booking and the rate confirmation,
at the tool level (the worker tests walk the whole path)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from dispatch.adapters.documents.pdf import render_rate_con
from dispatch.adapters.mock.mail import MockMailbox
from dispatch.config import TenantConfig
from dispatch.domain import Load, LoadStatus, Offer, TimeWindow, VettingReport, VettingVerdict
from dispatch.extraction.attachments import pdf_text
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.idempotency import Outbox
from dispatch.infra.mail_links import MailLink, MemoryMailLinks
from dispatch.offers import record
from dispatch.policies.engine import Mode
from dispatch.ports.base import Capability, NotFoundError, Port, ProviderUnavailableError
from dispatch.pricing import price_load
from dispatch.registry import Providers, build_providers
from dispatch.tools.base import Tool, ToolError
from dispatch.tools.catalog import build_tools
from dispatch.vetting import vet_offers, worst
from tests.conftest import make_config
from tests.integration.test_postings import accepted

CARRIER = "joe@swift-haul.example"
NAMES = ["post_load", "list_offers", "counter_offer", "book_carrier"]


@dataclass
class Desk:
    providers: Providers
    tools: dict[str, Tool]
    links: MemoryMailLinks
    load: Load

    @property
    def mail(self) -> MockMailbox:
        mail = self.providers.first(Port.MAIL, Capability.MAIL_SEND)
        assert isinstance(mail, MockMailbox)
        return mail

    async def add(self, amount: int, mc: str | None = "123456", **fields: object) -> Offer:
        offer = Offer(load_id=self.load.id, party_name="Joe Carrier", mc_number=mc,
                      amount=Decimal(amount), channel="email", contact_email=CARRIER,
                      message_id=f"<o{amount}@carrier.example>")  # fmt: skip
        offer = offer.model_copy(update=fields)
        await record(self.providers.storage, offer)
        return offer

    async def stored(self) -> Load:
        return await self.providers.storage.get(self.load.id)

    async def run(self, tool: str, **args: object) -> dict[str, object]:
        result: dict[str, object] = json.loads(
            await self.tools[tool].run({"load_id": self.load.id, **args})
        )
        return result


@pytest.fixture
def config() -> TenantConfig:
    return make_config()


@pytest.fixture
async def desk(config: TenantConfig, tmp_path: Path) -> Desk:
    providers = build_providers(config)
    links = MemoryMailLinks()
    built = build_tools(providers, config, NAMES, outbox=Outbox(tenant_id="test"),
                        document_store=LocalDocumentStore(tmp_path), mail_links=links)  # fmt: skip
    tools = {t.name: t for t in built}
    load = accepted()
    origin = load.stops[0]
    assert origin.appointment is not None
    start = (datetime.now(UTC) + timedelta(days=2)).astimezone(origin.appointment.start.tzinfo)
    stops = [origin.model_copy(update={"appointment": TimeWindow(start=start)}), *load.stops[1:]]
    load = load.model_copy(update={"stops": stops})
    load = load.model_copy(update={"pricing": await price_load(providers, config.pricing, load)})
    await providers.storage.upsert(load)
    await tools["post_load"].run({"load_id": load.id, "rate": 732})
    return Desk(providers, tools, links, await providers.storage.get(load.id))


# --- vetting ---------------------------------------------------------------------------


def test_the_worst_verdict_wins_with_every_reason() -> None:
    ok = VettingReport(verdict=VettingVerdict.PASS, provider="fmcsa", legal_name="Swift LLC")
    young = VettingReport(verdict=VettingVerdict.WARN, provider="mock", reasons=["new authority"])
    assert worst([ok]) is ok
    both = worst([ok, young])
    assert (both.verdict, both.provider, both.legal_name) == ("warn", "fmcsa+mock", "Swift LLC")
    assert both.reasons == ["mock: new authority"]


async def test_each_offer_is_vetted_once_and_a_fresh_vetting_is_reused(desk: Desk) -> None:
    vetting = desk.providers.first(Port.VETTING, Capability.CARRIER_VET)
    await desk.add(900, "123456")
    await desk.add(800, "123451")
    await desk.add(700, "123450")
    await desk.add(600, None)
    load = await vet_offers(desk.providers, desk.load.id)
    verdicts = {o.mc_number: (o.vetting.verdict, o.vetting.reasons) for o in load.offers}  # type: ignore[union-attr]
    assert verdicts == {
        "123456": ("pass", []),
        "123451": ("warn", ["authority granted less than 90 days ago"]),
        "123450": ("fail", ["operating authority is not active"]),
        None: ("warn", ["no MC or DOT number: not vetted"]),
    }
    assert load.status is LoadStatus.CARRIER_VETTED and vetting.count("vet") == 3
    assert await vet_offers(desk.providers, desk.load.id) == load  # nothing new: no change

    await desk.add(880, "123456", message_id="<again@x>")  # the same carrier, same address
    await vet_offers(desk.providers, desk.load.id)
    assert vetting.count("vet") == 3
    await desk.add(870, "123456", message_id="<other@x>", contact_email="who@else.example")
    await vet_offers(desk.providers, desk.load.id)
    assert vetting.count("vet") == 4  # another address: asked again


@pytest.mark.parametrize(
    ("error", "verdict", "reason"),
    [
        (NotFoundError("no such MC"), "fail", "mock does not know MC 123456"),
        (ProviderUnavailableError("timeout"), "warn", "mock could not check it: timeout"),
    ],
)
async def test_a_provider_that_cannot_answer(
    desk: Desk, error: Exception, verdict: str, reason: str
) -> None:
    vetting = desk.providers.first(Port.VETTING, Capability.CARRIER_VET)
    vetting.vet = AsyncMock(side_effect=error)
    await desk.add(700)
    (offer,) = (await vet_offers(desk.providers, desk.load.id)).offers
    assert offer.vetting is not None
    assert (offer.vetting.verdict, offer.vetting.reasons) == (verdict, [reason])


# --- countering ------------------------------------------------------------------------


async def test_a_counter_goes_once_by_email_and_is_remembered(desk: Desk) -> None:
    offer = await desk.add(1900)
    await vet_offers(desk.providers, desk.load.id)
    for _ in range(2):  # a retried call sends nothing twice
        result = await desk.run("counter_offer", offer_id=offer.id, amount=805.4)
    assert result["countered"] == "805.40" and str(result["email"]).startswith(
        f"emailed to {CARRIER}"
    )
    (mail,) = desk.mail.outbox
    assert mail.to == [CARRIER] and mail.in_reply_to == offer.message_id
    assert mail.message_id == f"<counter.{offer.id}.80540@dispatch.invalid>"
    assert "We can do $805.40 all in." in mail.body_text
    assert desk.links.link_of("test", [mail.message_id]) == MailLink(
        desk.load.id, f"counter_offer:{offer.id}"
    )
    stored = (await desk.stored()).offers[0]
    assert stored.countered == Decimal("805.40") and stored.countered_at is not None
    listed = await desk.run("list_offers")
    assert listed["offers"][0]["we_countered"] == "805.40"  # type: ignore[index]
    step = listed["next_step"]  # countered once, still above the max buy: wait
    assert step["action"] == "wait" and step["tool_args"] is None  # type: ignore[index]


@pytest.mark.parametrize(
    ("amount", "fields", "error"),
    [
        (1900, {}, "a counter-offer is below their $1,900.00"),
        (0, {}, "a counter-offer is below their $1,900.00 and above 0"),
        (800, {"contact_email": None, "channel": "phone"}, "no email for Joe Carrier"),
    ],
)
async def test_counters_that_cannot_go(
    desk: Desk, amount: int, fields: dict[str, object], error: str
) -> None:
    offer = await desk.add(1900, **fields)
    with pytest.raises(ToolError, match=re.escape(error)):
        await desk.run("counter_offer", offer_id=offer.id, amount=amount)
    assert desk.mail.outbox == []


# --- booking ---------------------------------------------------------------------------


async def test_booking_takes_the_offer_sends_the_rate_con_and_clears_the_boards(
    desk: Desk,
) -> None:
    offer = await desk.add(700)
    await vet_offers(desk.providers, desk.load.id)
    for _ in range(2):  # a retried call books, renders and sends once
        result = await desk.run("book_carrier", offer_id=offer.id)
    assert (
        result["status"] == "booked" and result["postings_removed"] == "mockboard mockboard-00001"
    )
    load = await desk.stored()
    assert load.status is LoadStatus.BOOKED and load.rates.buy_rate == 700
    assert load.carrier is not None and load.carrier.offer_id == offer.id
    assert (load.carrier.name, load.carrier.email) == ("Mock Carrier 3456 LLC", CARRIER)
    assert [d.kind for d in load.documents] == ["rate_confirmation"]
    (mail,) = desk.mail.outbox
    assert mail.attachments[0].content.startswith(b"%PDF")
    assert desk.links.link_of("test", [mail.message_id or ""]) == MailLink(
        load.id, f"rate_confirmation:{offer.id}"
    )
    board = desk.providers.first(Port.LOADBOARD, Capability.REMOVE_POSTING)
    assert board.count("remove_posting") == 1
    assert [p.status for p in load.postings] == ["removed"]

    other = (await desk.stored()).offers[0].model_copy(update={"id": "of_other"})
    load = await desk.providers.storage.upsert(
        load.model_copy(update={"offers": [*load.offers, other]}), expected_version=load.version
    )
    with pytest.raises(ToolError, match="already booked with Mock Carrier 3456 LLC"):
        await desk.run("book_carrier", offer_id="of_other")


@pytest.mark.parametrize(
    ("mc", "vet", "error"),
    [
        ("123450", True, "failed vetting: operating authority is not active"),
        ("123456", False, "is not vetted yet"),
    ],
)
async def test_no_booking_without_a_carrier_that_could_pass(
    desk: Desk, mc: str, vet: bool, error: str
) -> None:
    offer = await desk.add(700, mc)
    if vet:
        await vet_offers(desk.providers, desk.load.id)
    with pytest.raises(ToolError, match=re.escape(error)):
        await desk.run("book_carrier", offer_id=offer.id)
    assert (await desk.stored()).status is not LoadStatus.BOOKED and desk.mail.outbox == []


async def test_a_phone_offer_is_booked_without_mail(desk: Desk) -> None:
    offer = await desk.add(700, contact_email=None, channel="phone", entered_by="Anna")
    await vet_offers(desk.providers, desk.load.id)
    result = await desk.run("book_carrier", offer_id=offer.id)
    assert result["rate_confirmation"] == (
        "no email for the carrier: send them the rate confirmation by hand"
    )
    assert desk.mail.outbox == [] and (await desk.stored()).documents[0].kind == "rate_confirmation"


async def test_policies_see_the_vetting_and_the_money(desk: Desk) -> None:
    offer = await desk.add(900)
    await vet_offers(desk.providers, desk.load.id)
    load = await desk.stored()
    assert load.pricing is not None and load.pricing.max_buy is not None
    book = desk.tools["book_carrier"].policy_args
    counter = desk.tools["counter_offer"].policy_args
    assert book is not None and counter is not None
    facts = await book({"load_id": load.id, "offer_id": offer.id})
    assert facts["vetting_verdict"] == "pass" and facts["offer_amount"] == 900
    assert facts["rate_to_max_buy"] == round(900 / float(load.pricing.max_buy), 3)
    facts = await counter({"load_id": load.id, "offer_id": offer.id, "amount": 805})
    assert facts["rate_to_max_buy"] == round(805 / float(load.pricing.max_buy), 3)
    assert await book({"load_id": load.id, "offer_id": "of_missing"}) == {}


def test_the_example_policies_book_only_passed_carriers() -> None:
    policies = TenantConfig.from_yaml("config/tenant.example.yaml", environ={}).policies
    for verdict, mode in (("pass", Mode.APPROVE), ("warn", Mode.DENY), ("unvetted", Mode.DENY)):
        decided = policies.decide("book_carrier", {"vetting_verdict": verdict}, external=True)
        assert decided.mode is mode, verdict
    above = policies.decide("counter_offer", {"rate_to_max_buy": 1.05}, external=True)
    assert above.mode is Mode.DENY


# --- the rate confirmation -------------------------------------------------------------


async def test_the_rate_con_shows_the_carrier_and_its_rate_not_the_shippers(desk: Desk) -> None:
    offer = await desk.add(700)
    await vet_offers(desk.providers, desk.load.id)
    await desk.run("book_carrier", offer_id=offer.id)
    load = await desk.stored()
    company = {"name": "Acme Freight LLC", "contact": "(555) 010-0100", "mc_number": "000000"}
    text = pdf_text(render_rate_con(load, company=company))
    for expected in ("RATE CONFIRMATION", "Acme Freight LLC", "MC 000000", "Load 30100001",
                     "Mock Carrier 3456 LLC", "123456", CARRIER, "$700.00 USD all in",
                     "Pickup", "Delivery", "Signature"):  # fmt: skip
        assert expected in text, expected
    assert "1,000" not in text  # what the shipper pays stays ours
    with pytest.raises(ValueError, match="no booked carrier"):
        render_rate_con(desk.load)


def test_a_rate_con_needs_no_offer() -> None:
    """Loads we haul are booked from a client's truck, not from an offer."""
    from dispatch.adapters.documents.pdf import render_rate_con
    from dispatch.domain import BookedCarrier, Direction, Load, LoadStatus

    load = Load(tenant_id="t", direction=Direction.CARRIER, status=LoadStatus.BOOKED,
                carrier=BookedCarrier(name="Client Carrier", rate=Decimal(1425)))  # fmt: skip
    assert render_rate_con(load).startswith(b"%PDF")
