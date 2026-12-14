"""The worker end to end, offline: mailbox → load → Telegram cards → buttons → done."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from dispatch.adapters.messaging.telegram import TelegramBot, keyboard, who_wrote
from dispatch.adapters.mock.mail import MockMailbox
from dispatch.config import InboxSettings
from dispatch.domain import Load, LoadStatus, Stop, TimeWindow
from dispatch.flows.base import RunOutcome
from dispatch.flows.inbound import InboundServices
from dispatch.flows.lifecycle_graph import load_thread_id
from dispatch.flows.tender_graph import open_flow
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.system_db import SystemDB, approval_cards
from dispatch.notify import TelegramNotifier
from dispatch.ports.base import AuthenticationError, Capability, Port, PortError
from dispatch.ports.mail import Attachment, MailMessage, OutgoingMail
from dispatch.ports.storage import LoadQuery
from dispatch.runtime_langchain.scripted import offline_model_factory, scripted_model
from dispatch.worker import OFFSET_COUNTER, START_COUNTER, Worker
from tests.conftest import DRIVER_MIKE, FLEET, fixture_text, make_config, make_email
from tests.sheets_fake import FakeWorksheet
from tests.telegram_fake import TOKEN, FakeTelegram

ANNA, BORIS, STRANGER = 1001, 1002, 9999


@dataclass
class World:
    worker: Worker
    telegram: FakeTelegram
    mailbox: MockMailbox
    db: SystemDB


@asynccontextmanager
async def make_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, flow: dict[str, Any] | None = None,
    **config: Any,
) -> AsyncIterator[World]:  # fmt: skip
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_GROUP_CHAT_ID", "-100")
    people = [{"name": "Anna", "telegram_id": ANNA}, {"name": "Boris", "telegram_id": BORIS}]
    settings = make_config(dispatchers=people, **config)
    telegram = FakeTelegram()
    bot = TelegramBot(tenant_id="test", transport=telegram.transport(), retry_delays=(0,))
    db = SystemDB(str(tmp_path / "system.sqlite"))
    db.set_counter("test", START_COUNTER, 1_700_000_000)  # first started in 2023
    notifier = TelegramNotifier(bot, settings, db)
    services = InboundServices(
        notifier=notifier,
        document_store=LocalDocumentStore(tmp_path / "docs"),
        rotation=lambda tenant, size: db.next_in_rotation(tenant, "dispatchers", size),
        mail_links=db,
        events=db,
        availabilities=db,
    )
    mailbox = MockMailbox(messages=[make_email(fixture_text("tender_starred_anon.txt"))])
    async with open_flow(
        settings, state_url="memory", offline=True, audit=db.audit_log("test"),
        idempotency=db.idempotency_store("test"), services=services, **(flow or {}),
    ) as tender_flow:  # fmt: skip
        worker = Worker(config=settings, flow=tender_flow, mailbox=mailbox, db=db,
                        notifier=notifier, bot=bot, long_poll=0)  # fmt: skip
        yield World(worker, telegram, mailbox, db)


@pytest.fixture
async def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[World]:
    async with make_world(tmp_path, monkeypatch) as made:
        yield made


def cards_sent(telegram: FakeTelegram) -> list[dict[str, object]]:
    return [m for m in telegram.sent("sendMessage") if telegram.buttons(m)]


async def test_an_email_becomes_a_load_card_and_an_approval_card(world: World) -> None:
    assert await world.worker.poll_mail_once() == 1
    tg = world.telegram
    documents = tg.sent("sendDocument")
    assert [d["chat_id"] for d in documents] == ["1001", "-100"]  # Anna, then the group
    document = documents[0]
    assert document["document"]["filename"] == "load_sheet_30100001.pdf"
    assert document["document"]["content"].startswith(b"%PDF")
    assert "New load tender" in document["caption"] and "Anna" in document["caption"]
    (card,) = cards_sent(tg)
    assert card["chat_id"] == "1001"  # Anna's load, Anna's private chat
    labels = [label for label, _ in tg.buttons(card)]
    assert labels == ["✅ Approve", "❌ Reject"]
    record = world.db.get_message("test", "<tender-1@example>")
    assert record is not None and (record.status, record.category) == ("done", "load_tender")
    assert world.mailbox.processed == {"<tender-1@example>"}


async def test_the_same_email_is_never_processed_twice(world: World) -> None:
    await world.worker.poll_mail_once()
    calls = len(world.telegram.calls)
    world.mailbox.processed.clear()  # the mailbox lost the mark: it shows the email again
    assert await world.worker.poll_mail_once() == 1
    assert len(world.telegram.calls) == calls  # no second card
    assert world.mailbox.processed == {"<tender-1@example>"}
    loads = await world.worker.flow.providers.storage.find(LoadQuery())
    assert len(loads) == 1


async def test_buttons_drive_the_run_to_the_end(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    approve = dict((label, data) for label, data in tg.buttons(desk))["✅ Approve"]

    tg.press(BORIS, approve, desk)  # any dispatcher may answer
    await world.worker.poll_telegram_once()
    edited = tg.sent("editMessageText")[-1]
    assert "Approved by Boris" in edited["text"]
    assert edited["reply_markup"] == '{"inline_keyboard": []}'  # buttons removed
    assert tg.sent("answerCallbackQuery")[-1]["text"] == "✅ Approved"

    desk_card, post_card = cards_sent(tg)  # the next approval: post to the load board
    assert str(desk_card["text"]).startswith("🔔 <b>Accept tender 30100001?</b>")
    assert str(post_card["text"]).startswith("🔔 <b>Post load 30100001 to load boards")
    tg.press(ANNA, dict(tg.buttons(post_card))["✅ Approve"], post_card)
    await world.worker.poll_telegram_once()
    summary = tg.sent("sendMessage")[-1]
    assert "Shipment 30100001" in summary["text"] and "accepted" in summary["text"]

    tg.press(ANNA, approve, desk)  # a late second press
    await world.worker.poll_telegram_once()
    assert tg.sent("answerCallbackQuery")[-1]["text"] == "Already decided"


async def test_strangers_cannot_press_buttons(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    tg.press(STRANGER, dict(tg.buttons(desk))["✅ Approve"], desk)
    await world.worker.poll_telegram_once()
    assert tg.sent("answerCallbackQuery")[-1]["text"] == "You are not on the dispatcher list"
    assert tg.sent("editMessageText") == []


async def test_a_reject_reaches_the_agent(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    tg.press(ANNA, dict(tg.buttons(desk))["❌ Reject"], desk)
    await world.worker.poll_telegram_once()
    assert "Rejected by Anna" in tg.sent("editMessageText")[-1]["text"]


async def test_start_tells_people_their_id(world: World) -> None:
    tg = world.telegram
    tg.say(ANNA, "/start")
    tg.say(STRANGER, "/id")
    assert await world.worker.poll_telegram_once() == 2
    anna, stranger = tg.sent("sendMessage")
    assert "1001" in anna["text"] and "You are Anna" in anna["text"]
    assert "9999" in stranger["text"] and "Ask your admin" in stranger["text"]
    assert await world.worker.poll_telegram_once() == 0  # the offset was saved


async def test_an_email_that_keeps_failing_is_set_aside(world: World) -> None:
    # offline extraction only reads known templates: a free-form offer fails each time
    offer: MailMessage = make_email(
        fixture_text("broker_offer_freeform_anon.txt"), message_id="<offer@x>"
    )
    world.mailbox.inbox = [offer]
    for attempt in (1, 2):
        await world.worker.poll_mail_once()
        record = world.db.get_message("test", "<offer@x>")
        assert record is not None and (record.status, record.attempts) == ("failed", attempt)
        assert world.mailbox.processed == set()
    await world.worker.poll_mail_once()
    assert world.mailbox.processed == {"<offer@x>"}
    notice = world.telegram.sent("sendMessage")[-1]
    assert notice["chat_id"] == "-100" and "after 3 attempts" in notice["text"]


async def test_refused_mail_access_keeps_the_worker_alive(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, tg = world.worker, world.telegram
    worker.auth_retry_seconds = 300

    async def refused(limit: int = 50, **_: object) -> list[MailMessage]:
        raise AuthenticationError("Google refused the refresh token (invalid_grant)")

    with monkeypatch.context() as patch:
        patch.setattr(world.mailbox, "list_unprocessed", refused)
        assert await worker.mail_pass() == 300  # back off instead of crashing
        assert await worker.mail_pass() == 300
    (notice,) = tg.sent("sendMessage")  # told once, not every pass
    assert notice["chat_id"] == "-100" and "invalid_grant" in notice["text"]

    tg.say(ANNA, "/id")  # the buttons and commands still work meanwhile
    assert await worker.poll_telegram_once() == 1

    assert await worker.mail_pass() == worker.poll_seconds  # re-authorized
    assert "Mail access is back" in tg.sent("sendMessage")[-1]["text"]
    assert world.mailbox.processed == {"<tender-1@example>"}


async def test_without_a_group_notices_reach_the_first_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    config = make_config(dispatchers=[{"name": "Anna", "telegram_id": ANNA}])
    tg = FakeTelegram()
    bot = TelegramBot(tenant_id="test", transport=tg.transport(), retry_delays=(0,))
    notifier = TelegramNotifier(bot, config, SystemDB(str(tmp_path / "system.sqlite")))
    await notifier.notice("⚠️ Mail access refused")
    (sent,) = tg.sent("sendMessage")
    assert sent["chat_id"] == str(ANNA)


# --- the bot client ------------------------------------------------------------------


async def test_rate_limits_wait_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    tg = FakeTelegram()
    tg.fail = [{"error_code": 429, "description": "Too Many Requests",
                "parameters": {"retry_after": 0}}]  # fmt: skip
    bot = TelegramBot(tenant_id="t", transport=tg.transport(), retry_delays=(0,))
    assert await bot.send_message(1, "hi") == 101


async def test_bot_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    tg = FakeTelegram()
    bot = TelegramBot(tenant_id="t", transport=tg.transport(), retry_delays=())
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(AuthenticationError, match="TELEGRAM_BOT_TOKEN"):
        await bot.get_me()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "wrong")
    with pytest.raises(AuthenticationError, match="Unauthorized"):
        await bot.get_me()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    tg.fail = [{"error_code": 400, "description": "Bad Request: chat not found"}]
    with pytest.raises(PortError, match="chat not found"):
        await bot.send_message(5, "x")
    with pytest.raises(ValueError, match="64 bytes"):
        keyboard([[("x", "y" * 65)]])


async def test_who_wrote_lists_people_and_groups_without_confirming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    tg = FakeTelegram()
    tg.say(ANNA, "/start")
    tg.updates.append({"update_id": 50, "message": {
        "from": {"id": BORIS, "first_name": "Boris", "username": "boris_d"},
        "chat": {"id": -100555, "type": "supergroup", "title": "Dispatch"}, "text": "/id",
    }})  # fmt: skip
    tg.updates.append({"update_id": 51, "message": {
        "from": {"id": 7, "is_bot": True}, "chat": {"id": 7, "type": "private"}, "text": "x",
    }})  # fmt: skip
    bot = TelegramBot(tenant_id="t", transport=tg.transport())
    people, groups = who_wrote(await bot.get_updates(None, wait=0))
    assert people == {ANNA: "?", BORIS: "Boris (@boris_d)"}  # bots are left out
    assert groups == {-100555: "Dispatch"}
    assert "offset" not in tg.sent("getUpdates")[0]  # nothing confirmed: the worker still sees them


async def test_the_token_never_reaches_the_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    bot = TelegramBot(tenant_id="t", transport=FakeTelegram().transport())
    with caplog.at_level(logging.INFO, logger="httpx"):
        logging.getLogger("httpx").info(
            'HTTP Request: %s %s "%s"', "POST", f"https://api.telegram.org/bot{TOKEN}/getMe", "200"
        )
        await bot.get_me()
    assert TOKEN not in caplog.text and "/bot***/getMe" in caplog.text


# --- which mail: new only, one label, or the recent days with a check -------------------


def received(hours_ago: float, message_id: str = "<tender-1@example>") -> MailMessage:
    email = make_email(fixture_text("tender_starred_anon.txt"), message_id)
    return email.model_copy(update={"received_at": datetime.now(UTC) - timedelta(hours=hours_ago)})


async def test_new_mode_reads_only_mail_after_the_first_start(world: World) -> None:
    world.db.set_counter("test", START_COUNTER, 0)  # the worker never ran
    assert await world.worker.poll_mail_once() == 0  # mail already there is left to people
    assert world.db.get_counter("test", START_COUNTER)  # the first start is remembered
    world.mailbox.inbox.append(received(-0.01, "<fresh@x>"))  # arrives after the start
    assert await world.worker.poll_mail_once() == 1
    assert world.mailbox.processed == {"<fresh@x>"}


async def test_a_label_limits_what_is_read(world: World) -> None:
    world.worker.inbox = InboxSettings(label="tenders")
    assert await world.worker.poll_mail_once() == 0
    world.mailbox.labels["<tender-1@example>"] = {"tenders"}
    assert await world.worker.poll_mail_once() == 1


async def test_recent_mode_catches_missed_mail_and_lost_cards(world: World) -> None:
    tg = world.telegram
    world.worker.inbox = InboxSettings(scan="recent", recent_days=7)
    email = received(48)
    world.mailbox.inbox = [email, received(24 * 9, "<too-old@x>")]
    world.mailbox.processed.add(email.message_id)  # marked in the mailbox, unknown here
    assert await world.worker.poll_mail_once() == 0

    assert await world.worker.check_recent() == {"missed": 1}
    assert len(cards_sent(tg)) == 1
    assert "🔎 Mail of the last 7 days checked: 1 missed email(s) processed." in str(
        tg.sent("sendMessage")[-1]["text"]
    )
    record = world.db.get_message("test", "<too-old@x>")
    assert record is None  # outside the window

    with world.db.engine.begin() as conn:  # the card never reached anyone
        conn.execute(approval_cards.delete())
    assert await world.worker.check_recent() == {"cards": 1}
    assert len(cards_sent(tg)) == 2

    sent = len(tg.calls)
    assert await world.worker.check_recent() == {}  # everything handled: nothing said
    assert len(tg.calls) == sent


async def test_recent_check_continues_a_run_that_stopped(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.worker.inbox = InboxSettings(scan="recent")
    world.mailbox.inbox = [received(1)]
    await world.worker.poll_mail_once()
    continued: list[str] = []

    async def stopped(thread_id: str) -> RunOutcome:
        return RunOutcome(thread_id=thread_id, status="failed", error="load board down")

    async def process(thread_id: str, email: MailMessage) -> RunOutcome:
        continued.append(thread_id)
        return RunOutcome(thread_id=thread_id, status="finished")

    monkeypatch.setattr(world.worker.flow, "status", stopped)
    monkeypatch.setattr(world.worker.flow, "process", process)
    assert await world.worker.check_recent() == {"continued": 1}
    assert len(continued) == 1


# --- the same shipment in a new email -----------------------------------------------

PICKUP = "*03/31/2025 07:00:00 EASTERN TIME*"


def resent(message_id: str, *, pickup: str = PICKUP) -> MailMessage:
    body = fixture_text("tender_starred_anon.txt").replace(PICKUP, pickup)
    return make_email(body, message_id)


async def loads_of(world: World) -> list[Load]:
    return await world.worker.flow.providers.storage.find(LoadQuery())


async def test_a_resent_tender_is_the_same_load(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    world.mailbox.inbox.append(resent("<tender-2@example>"))
    assert await world.worker.poll_mail_once() == 1
    assert len(await loads_of(world)) == 1
    assert len(cards_sent(tg)) == 1  # no second set of approvals
    assert len(tg.sent("sendDocument")) == 2  # the first card only (Anna and the group)
    assert str(tg.sent("sendMessage")[-1]["text"]).startswith(
        "♻️ Load 30100001 came again, nothing new"
    )
    record = world.db.get_message("test", "<tender-2@example>")
    assert record is not None and record.status == "done"


async def test_a_revised_tender_updates_the_unanswered_load(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    world.mailbox.inbox.append(
        resent("<tender-2@example>", pickup="*04/01/2025 07:00:00 EASTERN TIME*")
    )
    assert await world.worker.poll_mail_once() == 1
    (load,) = await loads_of(world)
    assert load.origin is not None and load.origin.appointment is not None
    assert f"{load.origin.appointment.start:%m/%d}" == "04/01"
    notice = str(tg.sent("sendMessage")[-1]["text"])
    assert (
        notice
        == "♻️ Load 30100001 updated from a new email: pickup Mon 03/31 07:00 → Tue 04/01 07:00"
    )
    updated = tg.sent("sendDocument")[-1]
    assert "Load updated" in updated["caption"] and "04/01" in updated["caption"]
    assert [d.kind for d in load.documents].count("load_sheet") == 2  # a fresh sheet
    assert len(cards_sent(tg)) == 1


async def test_an_answered_load_is_left_as_agreed(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    tg.press(ANNA, dict(tg.buttons(desk))["✅ Approve"], desk)  # the tender is accepted
    await world.worker.poll_telegram_once()
    world.mailbox.inbox.append(
        resent("<tender-2@example>", pickup="*04/01/2025 07:00:00 EASTERN TIME*")
    )
    assert await world.worker.poll_mail_once() == 1
    (load,) = await loads_of(world)
    assert load.origin is not None and load.origin.appointment is not None
    assert f"{load.origin.appointment.start:%m/%d}" == "03/31"
    notice = str(tg.sent("sendMessage")[-1]["text"])
    assert notice.startswith("♻️ New email about load 30100001 (tender accepted) differs: pickup")
    assert "The load was not changed" in notice


async def test_a_rejected_tender_comes_back_when_asked_to_decide_again(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    tg.press(ANNA, dict(tg.buttons(desk))["❌ Reject"], desk)
    await world.worker.poll_telegram_once()
    load_id = world.db.get_message("test", "<tender-1@example>").load_id  # type: ignore[union-attr]
    assert load_id

    world.db.add_event("test", load_id, "post_again")  # not what it waits for: kept
    world.db.add_event("test", load_id, "decide_again")
    assert await world.worker.events_pass() == 1
    desk_cards = [c for c in cards_sent(tg) if "Accept tender" in str(c["text"])]
    assert len(desk_cards) == 2  # a new card for the new decision
    assert [e.kind for e in world.db.pending_events("test")] == ["post_again"]


async def test_an_action_cut_off_in_the_middle_is_announced_once(world: World) -> None:
    store = world.db.idempotency_store("test")
    store.begin("test:load:ld_x:tender_reply", action="tender_reply", load_id="ld_x")
    store.begin("test:load:ld_x:tender_reply", action="tender_reply")  # retried: in doubt
    await world.worker.events_pass()
    await world.worker.events_pass()
    notices = [m["text"] for m in world.telegram.sent("sendMessage") if "tender_reply" in m["text"]]
    assert len(notices) == 1
    assert "may or may not have happened" in notices[0]


async def test_events_for_a_finished_run_are_dropped(world: World) -> None:
    world.db.add_event("test", "ld_unknown", "offer", {"mc": "123456"})
    assert await world.worker.events_pass() == 0
    assert world.db.pending_events("test") == []


# --- tender deadlines ------------------------------------------------------------------


async def due_in(world: World, minutes: float, *, arrived_hours_ago: float = 3) -> Load:
    """The stored tender, now due `minutes` from now, received some hours before."""
    (load,) = await loads_of(world)
    now = datetime.now(UTC)
    changed = load.model_copy(
        update={
            "response_required_by": now + timedelta(minutes=minutes),
            "created_at": now - timedelta(hours=arrived_hours_ago),
        }
    )
    storage = world.worker.flow.providers.storage
    return await storage.upsert(changed, expected_version=load.version)


async def test_an_undecided_tender_is_reminded_once_then_flagged_once(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()  # the card to accept it is waiting
    await due_in(world, 30)
    now = datetime.now(UTC)
    assert await world.worker.deadline_pass(now) == 1
    assert await world.worker.deadline_pass(now + timedelta(minutes=5)) == 0
    reminder = tg.sent("sendMessage")[-1]
    text = str(reminder["text"])
    assert reminder["chat_id"] == "1001"  # Anna's load
    assert text.startswith("⏰ <b>Tender 30100001: respond by") and "(in 30 min)" in text
    assert "💡 Price check: accept: margin 26.8%" in text
    assert "The card to accept or decline it is waiting for an answer." in text
    assert tg.buttons(reminder) == []  # the card itself is the way to answer

    assert await world.worker.deadline_pass(now + timedelta(minutes=31)) == 1
    assert await world.worker.deadline_pass(now + timedelta(minutes=40)) == 0
    overdue = str(tg.sent("sendMessage")[-1]["text"])
    assert overdue.startswith("⌛ <b>Tender 30100001: the response deadline passed</b>")
    assert "Nothing was declined automatically" in overdue
    (load,) = await loads_of(world)
    assert load.status.value == "priced"  # still undecided: nothing happened by itself

    await due_in(world, 50)  # the shipper moved the deadline: reminded anew
    assert await world.worker.deadline_pass() == 1


async def test_decide_again_from_the_reminder(world: World) -> None:
    tg = world.telegram
    await world.worker.poll_mail_once()
    (desk,) = cards_sent(tg)
    tg.press(ANNA, dict(tg.buttons(desk))["❌ Reject"], desk)
    await world.worker.poll_telegram_once()
    load = await due_in(world, 45)
    assert await world.worker.deadline_pass() == 1
    reminder = tg.sent("sendMessage")[-1]
    assert "Nobody has decided it" in str(reminder["text"])
    assert tg.buttons(reminder) == [("🔁 Decide again", f"again:{load.id}")]

    tg.press(STRANGER, f"again:{load.id}", reminder)
    await world.worker.poll_telegram_once()
    assert tg.sent("answerCallbackQuery")[-1]["text"] == "You are not on the dispatcher list"
    tg.press(BORIS, f"again:{load.id}", reminder)
    tg.press(BORIS, f"again:{load.id}", reminder)  # pressed twice
    await world.worker.poll_telegram_once()
    assert "Asked to decide again by Boris" in str(tg.sent("editMessageText")[-1]["text"])
    assert tg.sent("answerCallbackQuery")[-1]["text"] == "Already asked"

    assert await world.worker.events_pass() == 1
    desk_cards = [c for c in cards_sent(tg) if "Accept tender" in str(c["text"])]
    assert len(desk_cards) == 2  # the desk decided afresh: a new card


async def test_no_deadline_notice_for_a_tender_that_came_in_late_or_long_ago(
    world: World,
) -> None:
    await world.worker.poll_mail_once()
    await due_in(world, 30, arrived_hours_ago=0)  # came in with 30 min left
    assert await world.worker.deadline_pass() == 0
    await due_in(world, -60 * 48)  # due two days ago: an old load, not news
    assert await world.worker.deadline_pass() == 0


# --- postings --------------------------------------------------------------------------


async def posted_load(world: World) -> Load:
    """The tender accepted and posted, both by buttons."""
    tg = world.telegram
    await world.worker.poll_mail_once()
    for _ in range(2):
        card = cards_sent(tg)[-1]
        tg.press(ANNA, dict(tg.buttons(card))["✅ Approve"], card)
        await world.worker.poll_telegram_once()
    (load,) = await loads_of(world)
    assert load.status is LoadStatus.POSTED and [p.status for p in load.postings] == ["active"]
    return load


async def change(world: World, load: Load, **update: object) -> Load:
    storage = world.worker.flow.providers.storage
    current = await storage.get(load.id)
    return await storage.upsert(current.model_copy(update=update), expected_version=current.version)


def with_pickup(load: Load, start: datetime) -> list[Stop]:
    origin = load.stops[0]
    assert origin.appointment is not None
    local = start.astimezone(origin.appointment.start.tzinfo)
    return [origin.model_copy(update={"appointment": TimeWindow(start=local)}), *load.stops[1:]]


async def test_postings_come_down_the_day_after_pickup(world: World) -> None:
    load = await posted_load(world)
    board = world.worker.flow.providers.all(Port.LOADBOARD)[0]
    now = datetime.now(UTC)
    await change(world, load, stops=with_pickup(load, now))
    assert await world.worker.postings_pass(now) == 0  # the pickup day is not over

    yesterday = await change(world, load, stops=with_pickup(load, now - timedelta(days=1)))
    assert await world.worker.postings_pass(now) == 1
    assert await world.worker.postings_pass(now) == 0  # once
    origin = yesterday.origin
    assert origin is not None and origin.appointment is not None
    day = f"{origin.appointment.start:%m/%d}"
    notice = world.telegram.sent("sendMessage")[-1]
    assert notice["chat_id"] == "1001"
    assert notice["text"] == (
        f"📤 Load 30100001 is off the load boards (mockboard): its pickup date {day} has passed."
    )
    (stored,) = await loads_of(world)
    assert [p.status for p in stored.postings] == ["expired"]
    assert board.count("remove_posting") == 1
    (entry,) = world.db.audit_log("test").events("postings.removed")
    assert entry.data["postings"] == ["mockboard mockboard-00001"]


async def test_a_booked_load_comes_off_the_boards(world: World) -> None:
    load = await posted_load(world)
    for status in (LoadStatus.OFFERS, LoadStatus.CARRIER_VETTED, LoadStatus.BOOKED):
        load = await change(world, load, status=status)
    assert await world.worker.postings_pass() == 1
    assert world.telegram.sent("sendMessage")[-1]["text"].endswith(": the load is booked.")


async def test_long_stale_postings_are_cleaned_up_quietly(world: World) -> None:
    await posted_load(world)  # the fixture's pickup was in 2025
    sent = len(world.telegram.sent("sendMessage"))
    assert await world.worker.postings_pass() == 1
    assert len(world.telegram.sent("sendMessage")) == sent
    (stored,) = await loads_of(world)
    assert [p.status for p in stored.postings] == ["expired"]


# --- carriers' offers ------------------------------------------------------------------


async def open_for_offers(world: World) -> Load:
    """Posted, with its pickup two days ahead (the fixture's is long past)."""
    load = await posted_load(world)
    return await change(world, load, stops=with_pickup(load, datetime.now(UTC) + timedelta(days=2)))


def texts_to(world: World, chat: str) -> list[str]:
    return [m["text"] for m in world.telegram.sent("sendMessage") if m["chat_id"] == chat]


CARRIER = "joe@swift-haul.example"


def carrier_writes(
    world: World,
    message_id: str,
    body: str,
    *,
    in_reply_to: str | None = None,
    attachments: list[Attachment] | None = None,
    subject: str = "Re: Load 30100001",
) -> None:
    world.mailbox.inbox.append(MailMessage(
        message_id=message_id, sender=CARRIER, sender_name="Joe Carrier",
        subject=subject, body_text=body, received_at=datetime.now(UTC),
        in_reply_to=in_reply_to, references=[in_reply_to] if in_reply_to else [],
        attachments=attachments or [],
    ))  # fmt: skip


def sent_mail(world: World) -> list[OutgoingMail]:
    """Mail to carriers (the tender reply to the shipper left out)."""
    mail = world.worker.flow.providers.first(Port.MAIL, Capability.MAIL_SEND)
    assert isinstance(mail, MockMailbox)
    return [m for m in mail.outbox if CARRIER in m.to]


def approve_last_card(world: World, who: int = ANNA) -> dict[str, object]:
    card = cards_sent(world.telegram)[-1]
    world.telegram.press(who, dict(world.telegram.buttons(card))["✅ Approve"], card)
    return card


async def test_a_carrier_email_wakes_the_load_run(world: World) -> None:
    load = await open_for_offers(world)
    before = len(world.telegram.sent("sendMessage"))
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900 all in. MC 123456")
    assert await world.worker.poll_mail_once() == 1
    stored = await loads_of(world)
    assert stored[0].status is LoadStatus.OFFERS and len(stored[0].offers) == 1
    record = world.db.get_message("test", "<offer-1@carrier.example>")
    assert record is not None and (record.category, record.load_id) == ("carrier_message", load.id)
    (notice,) = world.telegram.sent("sendMessage")[before:]
    assert notice["chat_id"] == "1001" and notice["text"].startswith("💰 Offer on load 30100001")
    (event,) = world.db.pending_events("test")
    assert (event.kind, event.load_id) == ("offer", load.id)

    # vetted (MC …6 passes the mock), above the max buy: a counter at the max buy
    assert await world.worker.events_pass() == 1
    assert world.db.pending_events("test") == []
    outcome = await world.worker.flow.status(load_thread_id("test", load.id))
    assert outcome is not None and outcome.status == "paused"
    assert [a.action for a in outcome.approvals] == ["counter_offer"]
    card = cards_sent(world.telegram)[-1]
    assert card["text"].startswith(
        "🔔 <b>Counter Joe Carrier (MC 123456) on load 30100001 with $805.00?</b>"
    )
    assert "✅ Vetting (mock): pass" in card["text"] and f"Approve emails {CARRIER}" in card["text"]
    (stored,) = await loads_of(world)
    assert stored.status is LoadStatus.CARRIER_VETTED
    assert stored.offers[0].vetting is not None and stored.offers[0].vetting.verdict == "pass"


async def test_dispatchers_enter_phone_offers(world: World) -> None:
    load = await open_for_offers(world)
    tg = world.telegram
    tg.say(BORIS, "/offer 30100001 MC123456 1850 Ops@Swift-Haul.example")
    await world.worker.poll_telegram_once()
    # the offset was lost (a crash right after): Telegram delivers the message again
    world.db.set_counter("test", OFFSET_COUNTER, tg.updates[-1]["update_id"])
    await world.worker.poll_telegram_once()

    (stored,) = await loads_of(world)
    (offer,) = stored.offers
    assert (offer.amount, offer.mc_number, offer.channel) == (1850, "123456", "phone")
    assert (offer.entered_by, offer.contact_email) == ("Boris", "ops@swift-haul.example")
    boris = texts_to(world, "1002")
    assert len(boris) == 2 and all(t.startswith("✅ Kept.") for t in boris)  # said again, kept once
    anna = [t for t in texts_to(world, "1001") if t.startswith("💰")]
    assert anna == [f"💰 Offer on load 30100001 ({load.lane()}): $1,850.00 from MC 123456, "
                    "entered by Boris.\nTarget buy $732 · max buy $805 · ⚠️ above the max buy"
                    ]  # fmt: skip
    assert [e.kind for e in world.db.pending_events("test")] == ["offer"]

    tg.say(ANNA, "/offer 30100001 MC123456 1800")  # the load's own dispatcher: one message
    await world.worker.poll_telegram_once()
    assert texts_to(world, "1001")[-1].startswith("✅ Kept.\n💰 Offer on load 30100001")
    assert len([t for t in texts_to(world, "1001") if t.startswith("💰")]) == 1


@pytest.mark.parametrize(
    ("user", "text", "reply"),
    [
        (STRANGER, "/offer 30100001 MC123456 1850", "Only dispatchers can enter offers."),
        (ANNA, "/offer 30100001 1850", "Usage: /offer"),
        (ANNA, "/offer 30100001 MC12 1850", "Not understood: MC12"),
        (ANNA, "/offer 99999999 MC123456 1850", "No open load matches 99999999"),
    ],
)
async def test_offer_command_replies(world: World, user: int, text: str, reply: str) -> None:
    await open_for_offers(world)
    world.telegram.say(user, text)
    await world.worker.poll_telegram_once()
    assert texts_to(world, str(user))[-1].startswith(reply)
    assert (await loads_of(world))[0].offers == []


# --- booking ---------------------------------------------------------------------------


async def booked_load(world: World) -> tuple[Load, OutgoingMail]:
    """An offer at the target buy or below: booked on approval; the rate con mail."""
    load = await open_for_offers(world)
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $700 all in. MC 123456")
    await world.worker.poll_mail_once()
    assert await world.worker.events_pass() == 1
    card = approve_last_card(world)
    assert card["text"].startswith(
        "🔔 <b>Book Mock Carrier 3456 LLC (MC 123456) on load 30100001 for $700.00?</b>"
    )
    assert f"rate confirmation goes to {CARRIER}" in card["text"]
    assert "Comes off the boards: mockboard mockboard-00001" in card["text"]
    await world.worker.poll_telegram_once()
    (rate_con,) = sent_mail(world)
    return await world.worker.flow.providers.storage.get(load.id), rate_con


async def test_a_good_offer_is_booked_and_the_signed_rate_con_dispatches_it(world: World) -> None:
    load, rate_con = await booked_load(world)
    assert load.status is LoadStatus.BOOKED and load.rates.buy_rate == 700
    assert load.carrier is not None and load.carrier.label() == "Mock Carrier 3456 LLC (MC 123456)"
    assert [p.status for p in load.postings] == ["removed"]
    assert [d.kind for d in load.documents][-1] == "rate_confirmation"
    assert rate_con.to == [CARRIER] and rate_con.in_reply_to == "<offer-1@carrier.example>"
    assert rate_con.subject.startswith("Rate confirmation - load 30100001")
    (pdf,) = rate_con.attachments
    assert pdf.filename == "rate_confirmation_30100001.pdf" and pdf.content.startswith(b"%PDF")
    assert rate_con.message_id == f"<ratecon.{load.id}.{load.carrier.offer_id}@dispatch.invalid>"
    summary = texts_to(world, "1001")[-1]
    assert summary.startswith("Shipment 30100001: booked")
    assert "carrier Mock Carrier 3456 LLC (MC 123456) at $700.00" in summary
    outcome = await world.worker.flow.status(load_thread_id("test", load.id))
    assert outcome is not None and outcome.waiting_for == ["rate_con_signed", "dispatched", "offer"]

    signed = Attachment(filename="signed.pdf", mime_type="application/pdf", content=b"%PDF-1.7 x")
    carrier_writes(world, "<signed@carrier.example>", "Signed, attached.",
                   in_reply_to=rate_con.message_id, attachments=[signed])  # fmt: skip
    await world.worker.poll_mail_once()
    assert texts_to(world, "1001")[-1].startswith(
        "✍️ Load 30100001: Mock Carrier 3456 LLC (MC 123456) sent the rate confirmation back "
        "(signed.pdf)."
    )
    assert await world.worker.events_pass() == 1
    stored = await world.worker.flow.providers.storage.get(load.id)
    assert stored.status is LoadStatus.DISPATCHED
    assert "rate_confirmation_signed" in [d.kind for d in stored.documents]
    assert texts_to(world, "1001")[-1].startswith("Shipment 30100001: dispatched")
    outcome = await world.worker.flow.status(load_thread_id("test", load.id))
    assert outcome is not None and outcome.status == "finished"
    assert len(sent_mail(world)) == 1  # nothing was sent twice


async def test_a_counter_offer_goes_by_email_and_the_answer_is_booked(world: World) -> None:
    load = await open_for_offers(world)
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
    await world.worker.poll_mail_once()
    await world.worker.events_pass()
    approve_last_card(world)  # the counter at the max buy
    await world.worker.poll_telegram_once()
    (counter,) = sent_mail(world)
    first = (await world.worker.flow.providers.storage.get(load.id)).offers[0]
    assert counter.to == [CARRIER] and counter.in_reply_to == "<offer-1@carrier.example>"
    assert counter.message_id == f"<counter.{first.id}.80500@dispatch.invalid>"
    assert "We can do $805.00 all in." in counter.body_text
    assert first.countered == 805

    carrier_writes(world, "<offer-2@carrier.example>", "OK, $805 works. MC 123456",
                   in_reply_to=counter.message_id)  # fmt: skip
    await world.worker.poll_mail_once()
    record = world.db.get_message("test", "<offer-2@carrier.example>")
    assert record is not None and record.load_id == load.id
    assert await world.worker.events_pass() == 1
    card = approve_last_card(world)  # countered once already: the answer at the max buy is booked
    assert "Book Mock Carrier 3456 LLC (MC 123456) on load 30100001 for $805.00?" in card["text"]
    await world.worker.poll_telegram_once()
    stored = await world.worker.flow.providers.storage.get(load.id)
    assert stored.status is LoadStatus.BOOKED and stored.rates.buy_rate == 805
    vetting = world.worker.flow.providers.first(Port.VETTING, Capability.CARRIER_VET)
    assert vetting.count("vet") == 1  # the second offer reused the fresh vetting
    assert [m.subject.split(" - ")[0] for m in sent_mail(world)] == [
        counter.subject.split(" - ")[0],
        "Rate confirmation",
    ]


@pytest.mark.parametrize(("mc", "verdict"), [("123451", "warn"), ("123450", "fail")])
async def test_a_carrier_that_did_not_pass_is_not_booked(
    world: World, mc: str, verdict: str
) -> None:
    load = await open_for_offers(world)
    before = len(cards_sent(world.telegram))
    carrier_writes(world, "<offer-1@carrier.example>", f"We can do it for $700. MC {mc}")
    await world.worker.poll_mail_once()
    assert await world.worker.events_pass() == 1
    assert len(cards_sent(world.telegram)) == before  # nothing to approve
    (stored,) = await loads_of(world)
    assert stored.status is LoadStatus.OFFERS and stored.offers[0].vetting.verdict == verdict  # type: ignore[union-attr]
    outcome = await world.worker.flow.status(load_thread_id("test", load.id))
    assert outcome is not None and outcome.waiting_for == ["offer"]


async def test_dispatchers_mark_booked_loads_dispatched(world: World) -> None:
    load, _ = await booked_load(world)
    tg = world.telegram
    for who, text in ((STRANGER, "/dispatched 30100001"), (BORIS, "/dispatched"),
                      (BORIS, "/dispatched 99999999")):  # fmt: skip
        tg.say(who, text)
    tg.say(BORIS, "/dispatched 30100001")
    await world.worker.poll_telegram_once()
    assert texts_to(world, str(STRANGER))[-1] == "Only dispatchers can mark loads dispatched."
    assert texts_to(world, "1002")[-3:] == [
        "Usage: /dispatched &lt;load ref&gt;",
        "No booked load matches 99999999.",
        "🚚 Load 30100001 goes to dispatched.",
    ]
    assert await world.worker.events_pass() == 1
    stored = await world.worker.flow.providers.storage.get(load.id)
    assert stored.status is LoadStatus.DISPATCHED


# --- negotiation: rules by default, an agent on request ---------------------------------


async def test_a_declined_counter_is_offered_again_with_negotiate(world: World) -> None:
    await open_for_offers(world)
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
    await world.worker.poll_mail_once()
    await world.worker.events_pass()
    card = cards_sent(world.telegram)[-1]
    world.telegram.press(ANNA, dict(world.telegram.buttons(card))["❌ Reject"], card)
    await world.worker.poll_telegram_once()
    assert sent_mail(world) == [] and not any(
        t.startswith("⚠️ Load") for t in texts_to(world, "1001")
    )

    world.telegram.say(BORIS, "/negotiate 30100001")
    await world.worker.poll_telegram_once()
    assert texts_to(world, "1002")[-1] == "🔁 Load 30100001: the offers are looked at again."
    assert await world.worker.events_pass() == 1
    again = cards_sent(world.telegram)[-1]
    assert again is not card and "Counter Joe Carrier (MC 123456)" in str(again["text"])


async def test_negotiate_is_for_dispatchers_and_open_loads(world: World) -> None:
    await open_for_offers(world)
    for who, text in ((STRANGER, "/negotiate 30100001"), (BORIS, "/negotiate"),
                      (BORIS, "/negotiate 99999999")):  # fmt: skip
        world.telegram.say(who, text)
    await world.worker.poll_telegram_once()
    assert texts_to(world, str(STRANGER))[-1] == "Only dispatchers can do that."
    assert texts_to(world, "1002")[-2:] == [
        "Usage: /negotiate &lt;load ref&gt;",
        "No load open for offers matches 99999999.",
    ]
    assert world.db.pending_events("test") == []


def says_it_countered(agent: str) -> BaseChatModel:
    """A negotiation model that claims the counter and calls nothing."""
    if agent == "negotiation":
        return scripted_model(lambda messages: AIMessage(content="I countered with $732."))
    return offline_model_factory(agent)


async def test_a_step_the_agent_leaves_undone_is_told_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_world(tmp_path, monkeypatch, negotiation={"mode": "agent"},
                          flow={"model_factory": says_it_countered}) as world:  # fmt: skip
        assert world.worker.flow.runtimes["negotiation"] == "langchain"
        await open_for_offers(world)
        before = len(cards_sent(world.telegram))
        carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
        await world.worker.poll_mail_once()
        await world.worker.events_pass()
        assert len(cards_sent(world.telegram)) == before and sent_mail(world) == []
        alert = texts_to(world, "1001")[-1]
        assert alert.startswith(
            "⚠️ Load 30100001: the rules say counter Joe Carrier (MC 123456) at $805.00 ("
        ), alert
        assert "the negotiation agent did not do it. It said: “I countered with $732.”" in alert
        assert alert.endswith("or now with /negotiate 30100001.")
        (judged,) = world.db.audit_log("test").events("negotiation.judged")
        assert judged.data["verdict"] == "missed" and judged.data["got"] == "nothing"

        world.telegram.say(ANNA, "/negotiate 30100001")  # the agent fails the same way
        await world.worker.poll_telegram_once()
        await world.worker.events_pass()
        alerts = [t for t in texts_to(world, "1001") if t.startswith("⚠️ Load 30100001")]
        assert len(alerts) == 1  # told once


def counters_too_low(agent: str) -> BaseChatModel:
    """A negotiation model that counters every offer at $700."""
    if agent != "negotiation":
        return offline_model_factory(agent)

    def script(messages: list[Any]) -> AIMessage:
        listed = next((m for m in messages if getattr(m, "name", None) == "list_offers"), None)
        if listed is None:
            task = next(m for m in messages if isinstance(m, HumanMessage)).text
            load_id = task.split("load ")[1].split(" ")[0]
            call = {"name": "list_offers", "args": {"load_id": load_id}, "id": "c1"}
            return AIMessage(content="", tool_calls=[call])
        if any(getattr(m, "name", None) == "counter_offer" for m in messages):
            return AIMessage(content="Countered at $700.")
        data = json.loads(str(listed.content))
        offer_id = data["offers"][0]["offer_id"]
        args = {"load_id": data["load_id"], "offer_id": offer_id, "amount": 700}
        call = {"name": "counter_offer", "args": args, "id": "c2"}
        return AIMessage(content="", tool_calls=[call])

    return scripted_model(script)


@pytest.mark.parametrize("model", ["rules-following", "too-low"])
async def test_agent_moves_are_judged_by_the_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    flow = {"model_factory": counters_too_low} if model == "too-low" else {}
    async with make_world(tmp_path, monkeypatch, negotiation={"mode": "agent"},
                          flow=flow) as world:  # fmt: skip
        await open_for_offers(world)
        carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
        await world.worker.poll_mail_once()
        await world.worker.events_pass()
        card = approve_last_card(world)  # the card shows the amount: a dispatcher may say no
        await world.worker.poll_telegram_once()
        (judged,) = world.db.audit_log("test").events("negotiation.judged")
        alerts = [t for t in texts_to(world, "1001") if t.startswith("⚠️ Load")]
        if model == "rules-following":
            assert "with $805.00?" in str(card["text"])
            assert judged.data["verdict"] == "right" and alerts == []
            return
        assert "with $700.00?" in str(card["text"])
        assert judged.data["verdict"] == "wrong_args"
        assert (
            judged.data["got"].startswith("counter_offer offer of_")
            and "$700.00" in judged.data["got"]
        )
        (alert,) = alerts
        assert "the negotiation agent asked for counter_offer offer of_" in alert


async def test_answers_find_the_load_when_the_mailbox_replaced_our_message_id(
    world: World,
) -> None:
    """Gmail sends our mail with a Message-ID of its own: answers point at that one."""
    mail = world.worker.flow.providers.first(Port.MAIL, Capability.MAIL_SEND)
    assert isinstance(mail, MockMailbox)
    mail.replaces_message_ids = True
    load = await open_for_offers(world)
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
    await world.worker.poll_mail_once()
    await world.worker.events_pass()
    approve_last_card(world)
    await world.worker.poll_telegram_once()
    (counter,) = sent_mail(world)
    replaced = mail.sent_ids[mail.outbox.index(counter)]
    assert replaced != counter.message_id

    # no load number anywhere: only the thread says which load it is about
    carrier_writes(world, "<offer-2@carrier.example>", "OK, $805 works. MC 123456",
                   in_reply_to=replaced, subject="Re: our counter offer")  # fmt: skip
    await world.worker.poll_mail_once()
    record = world.db.get_message("test", "<offer-2@carrier.example>")
    assert record is not None and record.load_id == load.id
    assert await world.worker.events_pass() == 1
    approve_last_card(world)
    await world.worker.poll_telegram_once()
    rate_con = sent_mail(world)[-1]
    replaced = mail.sent_ids[mail.outbox.index(rate_con)]

    signed = Attachment(filename="signed.pdf", mime_type="application/pdf", content=b"%PDF-1.7 x")
    carrier_writes(world, "<signed@carrier.example>", "Signed.", in_reply_to=replaced,
                   attachments=[signed], subject="Re: rate confirmation")  # fmt: skip
    await world.worker.poll_mail_once()
    assert await world.worker.events_pass() == 1
    stored = await world.worker.flow.providers.storage.get(load.id)
    assert stored.status is LoadStatus.DISPATCHED


async def test_with_a_label_answers_to_our_mail_are_read_without_it(world: World) -> None:
    """Gmail labels a whole conversation or nothing: a carrier's answer comes unlabelled."""
    mail = world.worker.flow.providers.first(Port.MAIL, Capability.MAIL_SEND)
    assert isinstance(mail, MockMailbox)
    mail.replaces_message_ids = True  # like Gmail
    load = await open_for_offers(world)
    world.worker.inbox = InboxSettings(label="dispatch")
    carrier_writes(world, "<offer-1@carrier.example>", "We can do it for $1,900. MC 123456")
    world.mailbox.labels["<offer-1@carrier.example>"] = {"dispatch"}
    carrier_writes(world, "<other@carrier.example>", "$500 for anything", subject="Hello")
    assert await world.worker.poll_mail_once() == 1
    await world.worker.events_pass()
    approve_last_card(world)
    await world.worker.poll_telegram_once()
    (counter,) = sent_mail(world)
    replaced = mail.sent_ids[mail.outbox.index(counter)]
    assert world.db.recent_sent_mail("test")[0] == replaced  # the id it went out with

    carrier_writes(world, "<offer-2@carrier.example>", "OK, $805 works. MC 123456",
                   in_reply_to=replaced)  # fmt: skip
    assert await world.worker.poll_mail_once() == 1
    record = world.db.get_message("test", "<offer-2@carrier.example>")
    assert record is not None and record.load_id == load.id
    assert world.db.get_message("test", "<other@carrier.example>") is None  # not ours to read
    assert await world.worker.events_pass() == 1
    card = approve_last_card(world)
    assert "Book Mock Carrier 3456 LLC (MC 123456) on load 30100001 for $805.00?" in card["text"]


async def replies(world: World, *messages: tuple[int, str]) -> list[str]:
    """What the bot answers to these messages, in order."""
    before = len(world.telegram.sent("sendMessage"))
    for user, text in messages:
        world.telegram.say(user, text)
    await world.worker.poll_telegram_once()
    return [m["text"] for m in world.telegram.sent("sendMessage")[before:]]


async def test_dispatchers_mark_trucks_free_and_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_world(tmp_path, monkeypatch, fleet=FLEET) as world:
        said = await replies(
            world,
            (ANNA, "/free 101 Savannah, GA"),
            (BORIS, "/free #101 Macon GA 12/31 08:00"),
            (ANNA, "/free 102 Atlanta, GA"),
        )
        free, again, other = (t for t in said if t.startswith("🟢"))  # and a card each
        assert free == "🟢 Truck 101 is free in Savannah, GA, now. Looking for loads…"
        assert "Truck 101 is free in Macon, GA, 12/31 08:00 EST" in again
        assert "Instead of Savannah, GA" in again
        marks = world.db.open_availabilities("test")
        assert [(a.unit_number, a.place, a.set_by) for a in marks] == [
            ("101", "Macon, GA", "Boris"),
            ("102", "Atlanta, GA", "Anna"),
        ]
        assert "free in Atlanta" in other
        busy, not_free = await replies(world, (ANNA, "/busy 101"), (ANNA, "/busy 101"))
        assert busy == "⚪ Truck 101 is no longer free."
        assert not_free == "Truck 101 was not marked free."
        assert [a.unit_number for a in world.db.open_availabilities("test")] == ["102"]


async def test_free_answers_mistakes_and_strangers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_world(tmp_path, monkeypatch, fleet=FLEET) as world:
        answers = await replies(
            world,
            (ANNA, "/free 999 Savannah, GA"),
            (ANNA, "/free 101 Atlantis"),
            (ANNA, "/busy"),
            (STRANGER, "/free 101 Savannah, GA"),
            (DRIVER_MIKE, "/busy 101"),
            (STRANGER, "/fleet"),
        )
        assert "No truck 999 in the fleet" in answers[0]
        assert "City, ST" in answers[1]
        assert answers[2] == "Usage: /busy &lt;unit&gt;"
        assert answers[3] == "Only dispatchers can mark trucks free."
        assert answers[4] == "Only dispatchers can mark trucks busy."
        assert answers[5] == "Only dispatchers can see the fleet."
        assert world.db.open_availabilities("test") == []


async def test_fleet_lists_trucks_drivers_and_where_they_are_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_world(tmp_path, monkeypatch, fleet=FLEET) as world:
        *_, listing = await replies(world, (ANNA, "/free 101 Savannah, GA"), (ANNA, "/fleet"))
        assert listing.splitlines() == [
            "<b>Pine Road Trucking LLC</b> (MC 223344)",
            "  truck 101 (53' Dry van): Mike; 🟢 free in Savannah, GA, now",
            "  truck 102 (53' Reefer): Lena; ⚪ busy",
            "<b>Delta Owner Ops</b> (MC 334455)",
            "  truck 201 (48' Flatbed): Omar (no Telegram); ⚪ busy",
        ]
        assert str(DRIVER_MIKE) not in listing  # chat ids stay out of cards


async def test_start_knows_our_drivers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with make_world(tmp_path, monkeypatch, fleet=FLEET) as world:
        (mike,) = await replies(world, (DRIVER_MIKE, "/start"))
        assert "You are Mike, truck 101: load instructions come here." in mike


async def test_a_fleet_in_google_sheets_names_the_rows_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tab = FakeWorksheet([
        ["Unit", "Equipment", "Client", "MC", "Driver"],
        ["101", "Dry van", "Pine Road", "223344", "Mike"],
        ["102", "Box truck", "Pine Road", "223344", "Lena"],
    ])  # fmt: skip
    sheets = {"sheet": FakeWorksheet(), "fleet_sheet": tab, "retry_delays": ()}
    async with make_world(
        tmp_path, monkeypatch, storage={"provider": "gsheets", "options": sheets},
        fleet={"source": "storage"},
    ) as world:  # fmt: skip
        listing, no_truck, stranger = await replies(
            world, (ANNA, "/fleet"), (ANNA, "/free 102 Atlanta, GA"), (STRANGER, "/start")
        )
        assert listing.splitlines() == [
            "<b>Pine Road</b> (MC 223344)",
            "  truck 101 (Dry van): Mike (no Telegram); ⚪ busy",
            "⚠️ Fleet tab, row 3, Equipment: 'Box truck' is not one of Dry van, Reefer, "
            "Flatbed, Step deck, Power only, Other equipment; the row is left out",
        ]
        assert no_truck == (
            "No truck 102 in the fleet: /fleet lists them. Some rows of the fleet could not "
            "be read: /fleet names them."
        )
        assert "the Fleet tab of the spreadsheet (Driver, Driver Telegram id)" in stranger
