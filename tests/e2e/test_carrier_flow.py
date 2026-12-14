"""Phase 3 gate: a truck of ours marked free goes all the way to a dispatched load, offline.

A dispatcher marks truck 101 free in Savannah; the code ranks the seeded board's loads;
the bid on the best one goes to its broker on an approval; the worker restarts; the
broker's rate confirmation answers the bid and books the truck; the driver gets the
instructions (forwarded by the dispatcher, or sent by the bot: DISPATCH_DRIVER_MESSAGES)
and the load is dispatched. The fleet comes from the config, or from the main database
it was imported into (DISPATCH_FLEET_SOURCE); the shortlist from the rules, or from the
dispatch agent the rules judge (`truck_dispatch.mode: agent`, on either runtime). As in
the brokered run, the outside (mail server, load board, Telegram) outlives the restarts
and everything of ours is opened again from storage. At the end nothing outside happened
twice and every external action is in the audit log.
"""

from __future__ import annotations

import os
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from dispatch.adapters.messaging.telegram import TelegramBot
from dispatch.adapters.mock.mail import MockMailbox
from dispatch.config import (
    AgentRuntime,
    DriverMessages,
    FleetSettings,
    FleetSourceName,
    TenantConfig,
)
from dispatch.domain import Direction, Load, LoadStatus
from dispatch.fleet import ConfigFleet, fleet_source, fleet_store, import_fleet
from dispatch.flows.inbound import InboundServices
from dispatch.flows.lifecycle_graph import load_thread_id
from dispatch.flows.tender_graph import open_flow
from dispatch.flows.truck_graph import truck_thread_id
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.system_db import SystemDB
from dispatch.notify import TelegramNotifier
from dispatch.ports.base import Capability, Port
from dispatch.ports.mail import MailMessage, OutgoingMail
from dispatch.ports.storage import LoadQuery
from dispatch.registry import Providers, build_providers, create_adapter
from dispatch.runtime_langchain.scripted import (
    extraction_script,
    offline_model_factory,
    scripted_model,
)
from dispatch.testing.boards import seeded_board
from dispatch.testing.scenarios import fixed_extraction
from dispatch.worker import START_COUNTER, Worker
from tests.conftest import DRIVER_MIKE, FLEET, fixture_text, golden, make_config
from tests.sheets_fake import FakeWorksheet
from tests.telegram_fake import TOKEN, FakeTelegram

NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)  # the board's loads pick up on 12/14
ANNA, BORIS = 1001, 1002
BROKER = "loads@quillstone-logistics.example"
# (how the driver gets the instructions, where the fleet is kept)
CASES: list[tuple[DriverMessages, FleetSourceName]] = [
    ("dispatcher", "config"), ("driver", "config"), ("dispatcher", "storage"),
]  # fmt: skip
POSTGRES_URL = os.environ.get("DISPATCH_TEST_POSTGRES_URL")


@dataclass
class Outside:
    """What a restart of ours does not touch."""

    config: TenantConfig
    services: Providers  # mail, load board, rates, miles, vetting, ELD: the mocks
    telegram: FakeTelegram
    inbox: MockMailbox  # the mailbox the worker reads
    state_url: str  # checkpoints
    system_url: str
    documents: Path

    @property
    def tenant(self) -> str:
        return self.config.tenant_id

    @property
    def sent(self) -> list[OutgoingMail]:
        mail = self.services.first(Port.MAIL, Capability.MAIL_SEND)
        assert isinstance(mail, MockMailbox)
        return mail.outbox


def outside(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    messages: DriverMessages,
    fleet: FleetSourceName,
    url: str | None = None,
    *,
    agent: AgentRuntime | None = None,  # the dispatch agent's runtime; None: the rules
    sheets: bool = False,  # loads and the fleet in Google Sheets (two tabs, kept in memory)
) -> Outside:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_GROUP_CHAT_ID", "-100")
    for module in ("dispatch.worker", "dispatch.truck_dispatch", "dispatch.flows.truck_graph"):
        monkeypatch.setattr(f"{module}.utcnow", lambda: NOW)
    policies = TenantConfig.from_yaml("config/tenant.example.yaml", environ={}).policies
    tenant = f"e2e{uuid.uuid4().hex[:8]}" if url else "test"  # Postgres is shared: a fresh tenant
    storage = {"provider": "sqlite", "options": {"path": str(tmp_path / "loads.sqlite")}}
    if url:
        storage = {"provider": "postgres", "options": {"url": url}}
    elif sheets:  # the same tabs across restarts, as a spreadsheet would be
        tabs = {"sheet": FakeWorksheet(), "fleet_sheet": FakeWorksheet(), "retry_delays": ()}
        storage = {"provider": "gsheets", "options": tabs}
    mocks = ("mail", "rates", "mileage", "vetting", "messaging", "eld")
    config = make_config(
        tenant_id=tenant,
        storage=storage,
        providers={**{p: [{"provider": "mock"}] for p in mocks}, "loadboard": [seeded_board()]},
        policies=policies.model_dump(mode="json"),
        dispatchers=[
            {"name": "Anna", "telegram_id": ANNA},
            {"name": "Boris", "telegram_id": BORIS},
        ],
        # kept in the main database: the YAML has no trucks, `fleet import` put them there
        fleet=FLEET if fleet == "config" else {"source": "storage"},
        truck_dispatch={"driver_messages": messages, "mode": "agent" if agent else "rules"},
        agent_runtime_overrides={"truck_dispatch": agent} if agent else {},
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


def models(agent: str) -> BaseChatModel:
    """Offline models; the extraction reads the broker's rate confirmation as its golden."""
    if agent == "extraction":
        rate_con = golden("rate_confirmation_dispatch_anon")["expected"]
        return scripted_model(extraction_script(fixed_extraction(rate_con)))
    return offline_model_factory(agent)


@asynccontextmanager
async def worker(world: Outside) -> AsyncIterator[Worker]:
    """Our side, opened from storage as at a start of the process."""
    config, tenant = world.config, world.tenant
    db = SystemDB(world.system_url)
    if db.get_counter(tenant, START_COUNTER) is None:
        db.set_counter(tenant, START_COUNTER, 1_700_000_000)
    storage = create_adapter(Port.STORAGE, config.storage, tenant_id=tenant)
    providers = Providers(tenant_id=tenant, storage=storage, by_port=world.services.by_port,
                          fleet=fleet_source(config, storage))  # fmt: skip
    bot = TelegramBot(tenant_id=tenant, transport=world.telegram.transport(), retry_delays=(0,))
    notifier = TelegramNotifier(bot, config, db)
    services = InboundServices(
        notifier=notifier,
        document_store=LocalDocumentStore(world.documents),
        rotation=lambda t, size: db.next_in_rotation(t, "dispatchers", size),
        mail_links=db,
        events=db,
        availabilities=db,
    )
    async with open_flow(
        config, state_url=world.state_url, offline=True,
        model_factory=models, providers=providers, audit=db.audit_log(tenant),
        idempotency=db.idempotency_store(tenant), services=services,
    ) as flow:  # fmt: skip
        yield Worker(config=config, flow=flow, mailbox=world.inbox, db=db, notifier=notifier,
                     bot=bot, long_poll=0)  # fmt: skip


def rate_con(answers: str | None) -> MailMessage:
    _, _, body = fixture_text("rate_confirmation_dispatch_anon.txt").partition("\n\n")
    return MailMessage(
        message_id="<ratecon-1@quillstone-logistics.example>", sender=BROKER,
        subject="Rate Confirmation - Load QL-48213", body_text=body, received_at=NOW,
        in_reply_to=answers, references=[answers] if answers else [],
    )  # fmt: skip


def cards(world: Outside) -> list[dict[str, Any]]:
    tg = world.telegram
    return [m for m in tg.sent("sendMessage") if tg.buttons(m)]


def press(world: Outside, card: dict[str, Any], label: str, who: int = ANNA) -> None:
    world.telegram.press(who, dict(world.telegram.buttons(card))[label], card)


def title(card: dict[str, Any]) -> str:
    return str(card["text"]).split("\n", 1)[0]


def to_driver(world: Outside) -> list[str]:
    return [m["text"] for m in world.telegram.sent("sendMessage")
            if str(m["chat_id"]) == str(DRIVER_MIKE)]  # fmt: skip


async def the_load(w: Worker) -> Load:
    """The only load: the one the broker's rate confirmation made (no copies, no repeats)."""
    (load,) = await w.flow.providers.storage.find(LoadQuery())
    return load


async def status(w: Worker, thread_id: str) -> str | None:
    outcome = await w.flow.status(thread_id)
    return outcome.status if outcome else None


async def import_into_storage(world: Outside) -> None:
    """`dispatch-spike fleet import`: the trucks of the config (and .env) into the main
    database, once, before the worker first starts."""
    storage = create_adapter(Port.STORAGE, world.config.storage, tenant_id=world.tenant)
    store = fleet_store(storage)
    assert store is not None
    seed = world.config.model_copy(update={"fleet": FleetSettings.model_validate(FLEET)})
    assert await import_fleet(seed, store) == {"carrier": 2, "truck": 3, "driver": 3}


async def walk(world: Outside, messages: DriverMessages) -> None:
    tg = world.telegram
    if world.config.fleet.source == "storage":
        await import_into_storage(world)

    # 1. truck 101 marked free: its shortlist; the best load's bid goes out on an approval
    async with worker(world) as w:
        from_config = isinstance(w.flow.providers.fleet, ConfigFleet)
        assert from_config is (world.config.fleet.source == "config")
        if world.config.truck_dispatch.mode == "agent":
            overrides = world.config.agent_runtime_overrides
            assert w.flow.runtimes["truck_dispatch"] == overrides["truck_dispatch"]
        tg.say(ANNA, "/free 101 Savannah, GA 12/14 08:00")
        await w.poll_telegram_once()
        shortlist = cards(world)[-1]
        assert title(shortlist) == (
            "🚚 <b>Truck 101 (53' Dry van)</b> · free in Savannah, GA, 12/14 08:00 EST"
        )
        assert "<b>#1 Savannah, GA → Dallas, TX</b>" in shortlist["text"]
        press(world, shortlist, "✉️ Bid #1")
        await w.poll_telegram_once()
        assert await w.events_pass() == 1
        bid_card = cards(world)[-1]
        assert title(bid_card) == "🔔 <b>Bid #1 for truck 101: $2,900</b>"
        assert world.sent == []  # nothing goes out before the approval
        press(world, bid_card, "✅ Approve")
        await w.poll_telegram_once()
        (bid,) = world.sent
        assert bid.to == [BROKER] and "Rate: $2,900.00 all in" in bid.body_text
        (item,) = w.db.open_availabilities(world.tenant)

    # 2. restarted with the bid out: the broker's rate confirmation books the truck
    async with worker(world) as w:
        world.inbox.inbox.append(rate_con(answers=bid.message_id))
        assert await w.poll_mail_once() == 1
        await w.events_pass()
        load = await the_load(w)
        assert load.direction is Direction.CARRIER and load.refs.shipment_id == "QL-48213"
        assert load.truck is not None and load.truck.unit_number == "101"
        assert load.truck.availability_id == item.id and load.assigned_dispatcher == "Anna"
        assert load.carrier is not None and load.carrier.name == "Pine Road Trucking LLC"
        assert load.carrier.rate == Decimal("2900")
        closed = w.db.availability(world.tenant, item.id)
        assert closed is not None and (closed.status, closed.load_id) == ("booked", load.id)
        assert await status(w, truck_thread_id(world.tenant, item.id)) == "finished"
        card = cards(world)[-1]
        assert str(card["chat_id"]) == str(ANNA)  # who marked the truck free

    # 3. restarted with the instructions' card open: forwarded by the dispatcher (“Sent”),
    # or sent to the driver by the bot on the approval
    async with worker(world) as w:
        if messages == "dispatcher":
            assert title(card) == "📋 <b>Instructions for truck 101 · Mike</b> · load QL-48213"
            press(world, card, "✅ Sent")
            await w.poll_telegram_once()
            assert await w.events_pass() == 1
            assert to_driver(world) == []
        else:
            assert title(card) == (
                "🔔 <b>Send the instructions to truck 101 · Mike?</b> · load QL-48213"
            )
            assert to_driver(world) == []  # nothing goes out before the approval
            press(world, card, "✅ Approve")
            await w.poll_telegram_once()
            (instructions,) = to_driver(world)
            assert instructions.startswith("Load QL-48213 · truck 101\n")
            assert "Coastal Paper Co" in instructions and "Rate" not in instructions
        load = await the_load(w)
        assert load.status is LoadStatus.DISPATCHED
        assert await status(w, load_thread_id(world.tenant, load.id)) == "finished"

        # 4. the same again (buttons pressed twice, the mail seen twice): nothing new
        first = tg.buttons(card)[0][0]  # ✅ Sent, or ✅ Approve
        for again, label in ((shortlist, "✉️ Bid #1"), (bid_card, "✅ Approve"), (card, first)):
            press(world, again, label, BORIS)
        await w.poll_telegram_once()
        answers = [a.get("text") for a in tg.sent("answerCallbackQuery")[-3:]]
        assert answers == ["Truck 101 is no longer free", "Already decided",
                           "The load is dispatched already" if messages == "dispatcher"
                           else "Already decided"]  # fmt: skip
        world.inbox.inbox.append(rate_con(answers=bid.message_id))
        await w.poll_mail_once()
        assert await w.events_pass() == 0
        assert w.db.pending_events(world.tenant) == []
        assert w.db.open_availabilities(world.tenant) == []
        audit = w.flow.audit

    # nothing outside happened twice
    assert len(world.sent) == 1
    assert len(to_driver(world)) == (1 if messages == "driver" else 0)
    shown = Counter(title(c).split("</b>")[0] for c in cards(world))
    assert set(shown.values()) == {1}, shown  # each card once

    # and every external action is in the audit log, once
    entries = audit.entries()  # type: ignore[attr-defined]
    tools = Counter(e.data["tool"] for e in entries if e.event == "tool.executed")
    expected = {"bid_load": 1, **({"dispatch_driver": 1} if messages == "driver" else {})}
    assert tools == expected
    actions = Counter(e.data["action"] for e in entries if e.event == "action.executed")
    # the notice: “Bid #1 sent”; the alert: “the instructions went to Mike”
    told = ({"instructions_card": 1} if messages == "dispatcher"
            else {"dispatch_driver": 1, "alert": 1})  # fmt: skip
    assert actions == {"shortlist_card": 1, "bid_load": 1, "notice": 1, **told}
    assert not [e for e in entries if e.event == "action.in_doubt"]
    (booked,) = [e.data for e in entries if e.event == "truck.booked"]
    assert booked["how"] == "an answer to our bid"
    # the dispatch agent's list was judged once, and right (so nobody was told)
    judged = [e.data["verdict"] for e in entries if e.event == "truck_dispatch.judged"]
    assert judged == (["right"] if world.config.truck_dispatch.mode == "agent" else [])


@pytest.mark.parametrize(("messages", "fleet"), CASES)
async def test_a_free_truck_goes_all_the_way_to_a_dispatched_load(
    messages: DriverMessages,
    fleet: FleetSourceName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await walk(outside(tmp_path, monkeypatch, messages, fleet), messages)


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_the_dispatch_agent_makes_the_list_on_either_runtime(
    runtime: AgentRuntime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = outside(tmp_path, monkeypatch, "dispatcher", "config", agent=runtime)
    await walk(world, "dispatcher")


async def test_loads_and_the_fleet_in_google_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = outside(tmp_path, monkeypatch, "dispatcher", "storage", sheets=True)
    await walk(world, "dispatcher")
    options = world.config.storage.options
    fleet_tab, loads_tab = options["fleet_sheet"], options["sheet"]
    assert fleet_tab.column("Unit") == ["101", "102", "201"]
    assert loads_tab.column("Status") == ["dispatched"]
    hauls = "Pine Road Trucking LLC (MC 223344, DOT 3344556), truck 101"
    assert loads_tab.column("Carrier") == [hauls]


@pytest.mark.postgres
@pytest.mark.skipif(not POSTGRES_URL, reason="DISPATCH_TEST_POSTGRES_URL not set")
@pytest.mark.parametrize(("messages", "fleet"), CASES)
async def test_the_same_on_postgres(
    messages: DriverMessages,
    fleet: FleetSourceName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await walk(outside(tmp_path, monkeypatch, messages, fleet, POSTGRES_URL), messages)
