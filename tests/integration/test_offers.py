"""Carriers' emails on our posted loads, offline: linked to the load, read, kept once."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from dispatch.config import AgentRuntime
from dispatch.domain import Load, LoadPosting, LoadStatus, TimeWindow, transition
from dispatch.flows.inbound import InboundServices, MemoryEvents, MemoryMailLinks
from dispatch.flows.tender_graph import TenderFlow, open_flow
from dispatch.notify import RecordingNotifier
from dispatch.offers import load_by_ref, record
from dispatch.ports.mail import MailMessage
from dispatch.registry import build_providers
from dispatch.runtime_langchain.scripted import (
    extraction_script,
    offline_model_factory,
    scripted_model,
)
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import Extractor, template_offer
from tests.conftest import make_config
from tests.integration.test_postings import accepted

RUNTIMES: list[AgentRuntime] = ["langchain", "anthropic"]
CARRIER = "joe@swift-haul.example"


@dataclass
class Desk:
    flow: TenderFlow
    api: FakeAnthropicAPI
    notifier: RecordingNotifier
    events: MemoryEvents
    links: MemoryMailLinks

    async def load(self, load_id: str) -> Load:
        return await self.flow.providers.storage.get(load_id)

    def notices(self) -> list[str]:
        return [text for kind, text in self.notifier.sent if kind == "notice"]


@asynccontextmanager
async def desk(
    runtime: AgentRuntime, reader: Extractor = template_offer, **config: Any
) -> AsyncIterator[Desk]:
    cfg = make_config(company={"name": "Acme Freight LLC", "contact": "(555) 010-0100",
                               "mc_number": "000000"}, **config)  # fmt: skip
    api = FakeAnthropicAPI(offer_reader=reader)

    def models(agent: str) -> BaseChatModel:
        if agent == "offer_intake":
            return scripted_model(extraction_script(reader))
        return offline_model_factory(agent)

    services = InboundServices(notifier=RecordingNotifier())
    async with open_flow(
        cfg, state_url="memory", runtime=runtime, providers=build_providers(cfg),
        model_factory=models, anthropic_client=api.client(), services=services,
    ) as flow:  # fmt: skip
        assert isinstance(services.notifier, RecordingNotifier)
        assert isinstance(services.events, MemoryEvents)
        assert isinstance(services.mail_links, MemoryMailLinks)
        yield Desk(flow, api, services.notifier, services.events, services.mail_links)


async def posted(d: Desk, *, pickup_in: timedelta = timedelta(days=3), shipment: str = "30100001",
                 posting: str = "mb-7") -> Load:  # fmt: skip
    load = accepted()
    origin = load.stops[0]
    assert origin.appointment is not None
    start = (datetime.now(UTC) + pickup_in).astimezone(origin.appointment.start.tzinfo)
    stops = [origin.model_copy(update={"appointment": TimeWindow(start=start)}), *load.stops[1:]]
    load = transition(load, LoadStatus.POSTED).model_copy(
        update={
            "stops": stops,
            "refs": load.refs.model_copy(update={"shipment_id": shipment}),
            "postings": [
                LoadPosting(
                    load_id=load.id, board="mockboard", posting_id=posting, rate=Decimal(1000)
                )
            ],
        }
    )
    return await d.flow.providers.storage.upsert(load)


def carrier_email(body: str, *, subject: str = "Re: Load 30100001", message_id: str = "<c1@x>",
                  in_reply_to: str | None = None) -> MailMessage:  # fmt: skip
    return MailMessage(
        message_id=message_id,
        sender=CARRIER,
        sender_name="Joe Carrier",
        subject=subject,
        body_text=body,
        received_at=datetime.now(UTC),
        in_reply_to=in_reply_to,
        references=[in_reply_to] if in_reply_to else [],
    )


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_a_carrier_email_becomes_an_offer_on_the_load(runtime: AgentRuntime) -> None:
    async with desk(runtime) as d:
        load = await posted(d)
        email = carrier_email("We can do it for $1,900 all in.\nJoe\nSwift Haul, MC 123456")
        outcome = await d.flow.process("m1", email)
        stored = await d.load(load.id)
    assert outcome.status == "finished"
    values = outcome.values
    assert (values["category"], values["offer_source"]) == ("carrier_message", "template")
    assert values["load_id"] == load.id and values["offer_id"] == stored.offers[0].id
    assert stored.status is LoadStatus.OFFERS
    (offer,) = stored.offers
    assert (offer.amount, offer.mc_number, offer.channel) == (Decimal(1900), "123456", "email")
    assert (offer.contact_email, offer.message_id) == (CARRIER, "<c1@x>")
    assert offer.party_name == "Joe Carrier"
    assert [(e["load_id"], e["kind"], e["payload"]) for e in d.events.queued] == [
        (load.id, "offer", {"offer_id": offer.id})
    ]
    (notice,) = d.notices()
    assert notice.startswith("💰 Offer on load 30100001 (Baldwinsville, NY → Taunton, MA): ")
    assert "$1,900.00 from Joe Carrier (MC 123456), by email from joe@swift-haul.example" in notice
    assert d.api.requests_for("offer_intake") == []  # the template read it


async def test_the_same_email_again_is_one_offer() -> None:
    async with desk("langchain") as d:
        load = await posted(d)
        email = carrier_email("We can do it for $1,900. MC 123456")
        await d.flow.process("m1", email)
        await d.flow.process("m1-again", email)  # a lost mailbox mark, a second worker
        stored = await d.load(load.id)
    assert len(stored.offers) == 1 and len(d.events.queued) == 1 and len(d.notices()) == 1


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_the_model_reads_what_the_template_cannot(runtime: AgentRuntime) -> None:
    seen: list[str] = []

    def reader(text: str) -> dict[str, Any]:
        seen.append(text)
        return {"is_offer": True, "amount_usd": 2100, "mc_number": "MC-123456",
                "dot_number": None, "carrier_name": "Swift Haul LLC", "contact_email": None,
                "contact_phone": "555-0100", "notes": "2h free detention"}  # fmt: skip

    async with desk(runtime, reader) as d:
        load = await posted(d)
        body = "We can cover it: twenty-one hundred, MC 123456.\n> posted at $1,000, MC 000000"
        outcome = await d.flow.process("m1", carrier_email(body))
        (offer,) = (await d.load(load.id)).offers
    assert outcome.values["offer_source"] == "llm"
    assert "Subject: Re: Load 30100001" in seen[0] and "posted at $1,000" in seen[0]
    assert (offer.amount, offer.mc_number, offer.party_name) == (2100, "123456", "Swift Haul LLC")
    assert (offer.contact_phone, offer.notes) == ("555-0100", "2h free detention")
    assert "Conditions: 2h free detention" in d.notices()[0]


async def test_our_own_mc_from_the_model_is_dropped() -> None:
    def reader(_text: str) -> dict[str, Any]:
        return {"is_offer": True, "amount_usd": 2100, "mc_number": "000000", "dot_number": None,
                "carrier_name": None, "contact_email": None, "contact_phone": None,
                "notes": None}  # fmt: skip

    async with desk("anthropic", reader) as d:
        load = await posted(d)
        await d.flow.process("m1", carrier_email("we can do it for twenty-one hundred"))
        (offer,) = (await d.load(load.id)).offers
    assert offer.mc_number is None and offer.party_name == "Joe Carrier"
    assert "⚠️ No MC or DOT number: the carrier cannot be vetted yet." in d.notices()[0]


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_an_answer_to_our_mail_skips_sorting(runtime: AgentRuntime) -> None:
    async with desk(runtime) as d:
        load = await posted(d)
        d.links.link_mail("test", "<counter-1@acme.example>", load.id, "counter_offer")
        email = carrier_email("ok, $1,950 then. MC 123456", subject="Re: your counter",
                              in_reply_to="<counter-1@acme.example>")  # fmt: skip
        outcome = await d.flow.process("m1", email)
        (offer,) = (await d.load(load.id)).offers
    assert outcome.values["intake_source"] == "thread"
    assert offer.amount == Decimal(1950)
    assert d.api.requests_for("intake") == []  # no model asked what it is


@pytest.mark.parametrize(
    ("body", "subject", "note"),
    [
        ("We can cover anything to the Southeast, $2,000, MC 123456", "Trucks",
         "Not linked to a load: it names none of our open loads."),
        ("Re 30100001 and 30100002: we can do it for $1,900, MC 123456", "Two loads",
         "Not linked to a load: it names several open loads (30100001, 30100002)."),
        ("We can cover it, what is the pickup number?", "Re: Load 30100001",
         "Linked to the load by its reference in the email; no price in it."),
    ],
)  # fmt: skip
async def test_carrier_mail_without_an_offer_is_a_notice(
    body: str, subject: str, note: str
) -> None:
    async with desk("langchain") as d:
        await posted(d)
        await posted(d, shipment="30100002", posting="mb-8")
        outcome = await d.flow.process("m1", carrier_email(body, subject=subject))
    assert outcome.values.get("offer_note") == note and "offer_id" not in outcome.values
    (notice,) = d.notices()
    assert notice.startswith("📨 carrier message")
    assert notice.endswith(note) and d.events.queued == []


async def test_a_load_past_its_pickup_day_takes_no_offers() -> None:
    async with desk("langchain") as d:
        load = await posted(d, pickup_in=timedelta(days=-2))
        await d.flow.process("m1", carrier_email("We can do it for $1,900. MC 123456"))
        stored = await d.load(load.id)
    assert stored.offers == [] and stored.status is LoadStatus.POSTED
    (notice,) = d.notices()
    assert notice.startswith("📨 carrier message about load 30100001: Re: Load 30100001")
    assert "An offer of $1,900.00, not kept: load 30100001 is past its pickup day." in notice


async def test_offers_pile_up_and_a_booked_load_takes_none() -> None:
    async with desk("langchain") as d:
        load = await posted(d)
        for i, amount in enumerate((1900, 1850)):
            email = carrier_email(f"can do it for ${amount}, MC 12345{i}", message_id=f"<c{i}@x>")
            await d.flow.process(f"m{i}", email)
        stored = await d.load(load.id)
        assert [o.amount for o in stored.offers] == [1900, 1850]
        assert stored.status is LoadStatus.OFFERS  # the second one leaves it there
        assert [ld.id for ld in await load_by_ref(d.flow.providers.storage, "#30100001")] == [
            load.id
        ]
        booked = stored.model_copy(update={"status": LoadStatus.BOOKED})
        await d.flow.providers.storage.upsert(booked, expected_version=stored.version)
        offer = stored.offers[0].model_copy(update={"id": "of_late"})
        with pytest.raises(ValueError, match="load 30100001 is booked"):
            await record(d.flow.providers.storage, offer)
        assert await load_by_ref(d.flow.providers.storage, "30100001") == []


async def test_an_answer_about_a_load_that_is_gone_is_a_notice() -> None:
    async with desk("langchain") as d:
        d.links.link_mail("test", "<counter-1@acme.example>", "ld_gone", "counter_offer")
        email = carrier_email("ok, $1,950. MC 123456", in_reply_to="<counter-1@acme.example>")
        outcome = await d.flow.process("m1", email)
    assert outcome.status == "finished"
    assert d.notices()[0].endswith("It answers our mail about load ld_gone, which is gone.")


async def test_loads_we_haul_take_no_carrier_mail() -> None:
    """A carrier-direction load booked for a client's truck is never matched to carrier
    mail: an attachment from the client is not a signed rate confirmation."""
    from dispatch.domain import BookedCarrier, Direction, LoadRefs, TruckAssignment
    from dispatch.offers import linkable

    storage = build_providers(make_config()).storage
    client = BookedCarrier(name="Client Carrier", mc_number="223344",
                           email="ops@client.example", rate=Decimal(1425))  # fmt: skip
    ours = Load(tenant_id="test", direction=Direction.CARRIER, status=LoadStatus.BOOKED,
                refs=LoadRefs(shipment_id="BP-1"), carrier=client,
                truck=TruckAssignment(truck_id="tr_1", unit_number="101"))  # fmt: skip
    brokered = ours.model_copy(update={"id": "ld_brokered", "direction": Direction.BROKERED,
                                       "truck": None})  # fmt: skip
    await storage.upsert(ours)
    await storage.upsert(brokered)
    found = await linkable(storage, "OPS@client.example")
    assert [ld.id for ld in found] == ["ld_brokered"]
    assert ours.carrier is not None and ours.carrier.offer_id is None
