"""Phase 2 gate: a brokered tender goes all the way to dispatched, offline.

The worker runs over durable state (SQLite files, or Postgres) and is restarted twice on
the way. The outside world (mail server, load board, vetting service, Telegram) outlives
those restarts, so its mocks are kept; everything of ours is opened again from storage.
At the end nothing outside happened twice and every external action is in the audit log.
"""

from __future__ import annotations

import os
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dispatch.adapters.messaging.telegram import TelegramBot
from dispatch.adapters.mock.mail import MockMailbox
from dispatch.config import AgentRuntime, TenantConfig
from dispatch.domain import Load, LoadStatus
from dispatch.flows.inbound import InboundServices
from dispatch.flows.lifecycle_graph import load_thread_id
from dispatch.flows.tender_graph import open_flow
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.system_db import SystemDB
from dispatch.notify import TelegramNotifier
from dispatch.policies.engine import Mode
from dispatch.ports.base import Capability, Port
from dispatch.ports.mail import Attachment, MailMessage, OutgoingMail
from dispatch.ports.storage import LoadQuery
from dispatch.registry import Providers, build_providers, create_adapter
from dispatch.worker import START_COUNTER, Worker
from tests.conftest import fixture_text, make_config
from tests.telegram_fake import TOKEN, FakeTelegram

# (agents' runtime, negotiation mode): the agent on both runtimes, and rules (no model)
CASES: list[tuple[AgentRuntime, str]] = [
    ("langchain", "agent"), ("anthropic", "agent"), ("anthropic", "rules"),
]  # fmt: skip
ANNA, BORIS = 1001, 1002
SHIPPER = "tenders@example-brewing.example"
GOOD, SHAKY = "joe@swift-haul.example", "sam@shaky-freight.example"  # MC …6 passes, …0 fails
NAMES = {GOOD: "Joe Carrier", SHAKY: "Sam Shaky"}
POSTGRES_URL = os.environ.get("DISPATCH_TEST_POSTGRES_URL")


@dataclass
class Outside:
    """What a restart of ours does not touch."""

    config: TenantConfig
    services: Providers  # mail, load board, rates, miles, vetting: the mocks
    telegram: FakeTelegram
    inbox: MockMailbox  # the mailbox the worker reads
    state_url: str  # checkpoints
    system_url: str
    documents: Path

    @property
    def sent(self) -> list[OutgoingMail]:
        mail = self.services.first(Port.MAIL, Capability.MAIL_SEND)
        assert isinstance(mail, MockMailbox)
        return mail.outbox

    def mock(self, port: Port, capability: Capability) -> object:
        return self.services.first(port, capability)


def outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, url: str | None = None
) -> Outside:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_GROUP_CHAT_ID", "-100")
    policies = TenantConfig.from_yaml("config/tenant.example.yaml", environ={}).policies
    tenant = f"e2e{uuid.uuid4().hex[:8]}" if url else "test"  # Postgres is shared: a fresh tenant
    sqlite = {"provider": "sqlite", "options": {"path": str(tmp_path / "loads.sqlite")}}
    storage = {"provider": "postgres", "options": {"url": url}} if url else sqlite
    config = make_config(
        tenant_id=tenant,
        storage=storage,
        policies=policies.model_dump(mode="json"),
        negotiation={"mode": mode},
        dispatchers=[
            {"name": "Anna", "telegram_id": ANNA},
            {"name": "Boris", "telegram_id": BORIS},
        ],
    )
    return Outside(
        config=config,
        services=build_providers(config),
        telegram=FakeTelegram(),
        inbox=MockMailbox(),
        state_url=url or f"sqlite:///{tmp_path / 'state.sqlite'}",
        system_url=url or str(tmp_path / "system.sqlite"),
        documents=tmp_path / "docs",
    )


@asynccontextmanager
async def worker(world: Outside, runtime: AgentRuntime) -> AsyncIterator[Worker]:
    """Our side, opened from storage as at a start of the process."""
    config, tenant = world.config, world.config.tenant_id
    db = SystemDB(world.system_url)
    if db.get_counter(tenant, START_COUNTER) is None:
        db.set_counter(tenant, START_COUNTER, 1_700_000_000)
    storage = create_adapter(Port.STORAGE, config.storage, tenant_id=tenant)
    providers = Providers(tenant_id=tenant, storage=storage, by_port=world.services.by_port)
    bot = TelegramBot(tenant_id=tenant, transport=world.telegram.transport(), retry_delays=(0,))
    notifier = TelegramNotifier(bot, config, db)
    services = InboundServices(
        notifier=notifier,
        document_store=LocalDocumentStore(world.documents),
        rotation=lambda t, size: db.next_in_rotation(t, "dispatchers", size),
        mail_links=db,
        events=db,
    )
    async with open_flow(
        config, state_url=world.state_url, runtime=runtime, offline=True, providers=providers,
        audit=db.audit_log(tenant), idempotency=db.idempotency_store(tenant), services=services,
    ) as flow:  # fmt: skip
        assert set(flow.runtimes.values()) == {runtime}
        yield Worker(config=config, flow=flow, mailbox=world.inbox, db=db, notifier=notifier,
                     bot=bot, long_poll=0)  # fmt: skip


def tender(pickup: datetime) -> MailMessage:
    """The anonymized tender, due tomorrow, picked up and delivered on `pickup`'s day."""
    day, due = f"{pickup:%m/%d/%Y}", f"{pickup - timedelta(days=2):%m/%d/%Y}"
    body = fixture_text("tender_starred_anon.txt")
    body = body.replace("03/27/2025 16:54:00", f"{due} 16:54:00").replace("03/31/2025", day)
    subject = "Tender - BRW1 - TAUNTON, MA"
    return MailMessage(message_id="<tender-1@example>", sender=SHIPPER, subject=subject,
                       body_text=body, received_at=datetime.now(UTC))  # fmt: skip


def carrier_mail(
    sender: str,
    message_id: str,
    body: str,
    *,
    answers: str | None = None,
    attachments: list[Attachment] | None = None,
) -> MailMessage:
    return MailMessage(
        message_id=message_id, sender=sender, sender_name=NAMES[sender],
        subject="Re: Load 30100001", body_text=body,
        received_at=datetime.now(UTC), in_reply_to=answers, references=[answers] if answers else [],
        attachments=attachments or [],
    )  # fmt: skip


def cards(world: Outside) -> list[dict[str, object]]:
    tg = world.telegram
    return [m for m in tg.sent("sendMessage") if tg.buttons(m)]


def approve(world: Outside, card: dict[str, object], who: int = ANNA) -> None:
    world.telegram.press(who, dict(world.telegram.buttons(card))["✅ Approve"], card)


def title(card: dict[str, object]) -> str:
    return str(card["text"]).split("\n", 1)[0]


async def the_load(w: Worker) -> Load:
    (load,) = await w.flow.providers.storage.find(LoadQuery())
    return load


async def walk(world: Outside, runtime: AgentRuntime) -> None:
    world.inbox.inbox.append(tender(datetime.now(UTC) + timedelta(days=3)))

    # 1. the tender: accepted and posted, each on a dispatcher's approval
    async with worker(world, runtime) as w:
        assert await w.poll_mail_once() == 1
        for expected in ("Accept", "Post"):
            card = cards(world)[-1]
            assert expected in title(card), title(card)
            approve(world, card)
            await w.poll_telegram_once()
        load = await the_load(w)
        assert load.status is LoadStatus.POSTED

        # 2. two carriers write: the cheaper one fails vetting, the other asks too much
        world.inbox.inbox += [
            carrier_mail(SHAKY, "<shaky-1@carrier.example>", "We can do it for $650. MC 123450"),
            carrier_mail(GOOD, "<good-1@carrier.example>", "We can do it for $900. MC 123456"),
        ]
        assert await w.poll_mail_once() == 2
        await w.events_pass()
        counter_card = cards(world)[-1]
        assert title(counter_card) == (
            "🔔 <b>Counter Joe Carrier (MC 123456) on load 30100001 with $805.00?</b>"
        ), title(counter_card)
        load = await the_load(w)
        shaky = next(o for o in load.offers if o.contact_email == SHAKY)
        assert shaky.vetting is not None and shaky.vetting.verdict == "fail"
        policy_args = w.flow.tools["book_carrier"].policy_args
        assert policy_args is not None
        view = await policy_args({"load_id": load.id, "offer_id": shaky.id})
        denied = world.config.policies.decide("book_carrier", view, external=True)
        assert denied.mode is Mode.DENY and "vetting_verdict" in denied.reason

    # 3. restarted with the counter's card open: approved now, it goes out once
    async with worker(world, runtime) as w:
        approve(world, counter_card)
        await w.poll_telegram_once()
        await w.events_pass()  # the second offer, held while the card was open
        (counter,) = [m for m in world.sent if m.to == [GOOD]]
        assert "We can do $805.00 all in." in counter.body_text
        world.inbox.inbox.append(carrier_mail(
            GOOD, "<good-2@carrier.example>", "OK, $805 works. MC 123456",
            answers=counter.message_id,
        ))  # fmt: skip
        assert await w.poll_mail_once() == 1
        await w.events_pass()
        book_card = cards(world)[-1]
        assert title(book_card) == (
            "🔔 <b>Book Mock Carrier 3456 LLC (MC 123456) on load 30100001 for $805.00?</b>"
        ), title(book_card)
        approve(world, book_card)
        await w.poll_telegram_once()
        load = await the_load(w)
        assert load.status is LoadStatus.BOOKED and load.rates.buy_rate == 805

    # 4. restarted while waiting for the signature: the signed copy dispatches the load
    async with worker(world, runtime) as w:
        rate_con = next(m for m in world.sent if m.attachments)
        signed = Attachment(filename="signed.pdf", mime_type="application/pdf",
                            content=b"%PDF-1.7 signed")  # fmt: skip
        reply = carrier_mail(GOOD, "<good-3@carrier.example>", "Signed, attached.",
                             answers=rate_con.message_id, attachments=[signed])  # fmt: skip
        world.inbox.inbox.append(reply)
        assert await w.poll_mail_once() == 1
        assert await w.events_pass() == 1
        load = await the_load(w)
        assert load.status is LoadStatus.DISPATCHED
        outcome = await w.flow.status(load_thread_id(world.config.tenant_id, load.id))
        assert outcome is not None and outcome.status == "finished"

        # 5. the same again (a button pressed twice, mail seen twice): nothing new happens
        approve(world, book_card, BORIS)
        approve(world, counter_card, BORIS)
        await w.poll_telegram_once()
        world.inbox.inbox.append(reply)
        await w.poll_mail_once()
        assert await w.events_pass() == 0
        audit = w.flow.audit
        assert w.db.pending_events(world.config.tenant_id) == []

    # nothing outside happened twice
    to = Counter(m.to[0] for m in world.sent)
    assert to == {SHIPPER: 1, GOOD: 2}  # the tender reply; the counter and the rate con
    assert rate_con.attachments[0].filename == "rate_confirmation_30100001.pdf"
    assert rate_con.attachments[0].content.startswith(b"%PDF")
    board = world.mock(Port.LOADBOARD, Capability.POST_LOAD)
    assert (board.count("post_load"), board.count("remove_posting")) == (1, 1)  # type: ignore[attr-defined]
    vetting = world.mock(Port.VETTING, Capability.CARRIER_VET)
    assert vetting.count("vet") == 2  # type: ignore[attr-defined]  # the good carrier once
    assert load.carrier is not None and load.carrier.email == GOOD
    assert {"rate_confirmation", "rate_confirmation_signed"} <= {d.kind for d in load.documents}

    # and every external action is in the audit log, once
    entries = audit.entries()  # type: ignore[attr-defined]
    tools = Counter(e.data["tool"] for e in entries if e.event == "tool.executed")
    assert tools == {"accept_tender": 1, "post_load": 1, "counter_offer": 1, "book_carrier": 1}
    actions = Counter(e.data["action"] for e in entries if e.event == "action.executed")
    assert actions == {"tender_reply": 1, "counter_offer": 1, "rate_confirmation": 1,
                       "remove_postings": 1}  # fmt: skip
    assert not [e for e in entries if e.event == "action.in_doubt"]


@pytest.mark.parametrize(("runtime", "mode"), CASES)
async def test_a_tender_goes_all_the_way_to_dispatched(
    runtime: AgentRuntime, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await walk(outside(tmp_path, monkeypatch, mode), runtime)


@pytest.mark.postgres
@pytest.mark.skipif(not POSTGRES_URL, reason="DISPATCH_TEST_POSTGRES_URL not set")
@pytest.mark.parametrize(("runtime", "mode"), CASES)
async def test_the_same_on_postgres(
    runtime: AgentRuntime, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await walk(outside(tmp_path, monkeypatch, mode, POSTGRES_URL), runtime)
