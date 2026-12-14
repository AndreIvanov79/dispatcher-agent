"""A truck marked free, through the worker: shortlist card → bid → approval → email."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from dispatch.adapters.mock.mail import MockMailbox
from dispatch.domain import Direction, Load, LoadStatus
from dispatch.ports.base import Capability, Port
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.ports.storage import LoadQuery
from dispatch.runtime_langchain.scripted import (
    extraction_script,
    offline_model_factory,
    scripted_model,
)
from dispatch.testing.boards import seeded_board
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import SCENARIOS, Action, Turn
from tests.conftest import FLEET, fixture_text, golden
from tests.integration.test_worker import ANNA, BORIS, STRANGER, World, make_world

NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)  # the board's loads pick up on 12/14


def ports(**extra: Any) -> dict[str, Any]:
    mocks = ("mail", "rates", "mileage", "vetting", "messaging", "eld")
    return {**{p: [{"provider": "mock"}] for p in mocks}, "loadboard": [seeded_board()], **extra}


@asynccontextmanager
async def truck_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **config: Any
) -> AsyncIterator[World]:
    for module in ("dispatch.worker", "dispatch.truck_dispatch", "dispatch.flows.truck_graph"):
        monkeypatch.setattr(f"{module}.utcnow", lambda: NOW)
    config.setdefault("providers", ports())
    async with make_world(tmp_path, monkeypatch, fleet=FLEET, **config) as world:
        yield world


def outbox(world: World) -> MockMailbox:
    mail: MockMailbox = world.worker.flow.providers.first(Port.MAIL, Capability.MAIL_SEND)
    return mail


def messages(world: World, since: int = 0) -> list[dict[str, Any]]:
    return world.telegram.sent("sendMessage")[since:]


def texts(world: World, since: int = 0) -> list[str]:
    return [m["text"] for m in messages(world, since)]


async def say(world: World, user: int, text: str) -> list[dict[str, Any]]:
    before = len(messages(world))
    world.telegram.say(user, text)
    await world.worker.poll_telegram_once()
    return messages(world, before)


async def press(world: World, user: int, message: dict[str, Any], label: str) -> list[str]:
    """Press a button and let the events reach the run; what the bot said then."""
    data = dict(world.telegram.buttons(message))[label]
    before = len(messages(world))
    world.telegram.press(user, data, message)
    await world.worker.poll_telegram_once()
    await world.worker.events_pass()
    return texts(world, before)


def last_card(world: World) -> dict[str, Any]:
    return [m for m in messages(world) if world.telegram.buttons(m)][-1]


def callback_answers(world: World) -> list[str]:
    return [a.get("text", "") for a in world.telegram.sent("answerCallbackQuery")]


async def free_101(world: World) -> dict[str, Any]:
    said = await say(world, ANNA, "/free 101 Savannah, GA 12/14 08:00")
    assert said[0]["text"].startswith("🟢 Truck 101 is free in Savannah, GA, 12/14 08:00 EST.")
    card = said[1]
    assert str(card["chat_id"]) == str(ANNA)  # to whoever marked it free
    return card


async def test_a_free_truck_gets_a_ranked_shortlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        card = await free_101(world)
        text = card["text"]
        lines = text.splitlines()
        assert (
            lines[0] == "🚚 <b>Truck 101 (53' Dry van)</b> · free in Savannah, GA, 12/14 08:00 EST"
        )
        assert lines[1] == "Mike · Pine Road Trucking LLC (MC 223344)"
        assert lines[2] == "11 loads found, 5 set aside: best first."
        assert "<b>#1 Savannah, GA → Dallas, TX</b> · 12/14 → 12/16" in text
        assert "$2,900 · 1010 mi · $2.87/mi · all-in $2.87 (0 mi empty) · +20% market" in text
        assert "Quillstone Logistics MC 614402 ✓ · bid $2,900" in text
        assert "Set aside:" in text and "and 2 more" in text
        assert [label for label, _ in world.telegram.buttons(card)] == [
            "✉️ Bid #1", "✉️ Bid #2", "✉️ Bid #3", "✉️ Bid #4", "✉️ Bid #5",
            "🔄 Refresh", "✖ Done",
        ]  # fmt: skip
        (item,) = world.db.open_availabilities("test")
        extra = world.db.availability_extra("test", item.id)
        assert extra["round"] == 1 and len(extra["shortlist"]["picks"]) == 5
        assert "3001" not in text  # no chat ids on cards


async def test_a_bid_goes_out_once_after_its_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        card = await free_101(world)
        said = await press(world, ANNA, card, "✉️ Bid #1")
        assert callback_answers(world)[-1] == "✉️ Preparing the bid"
        (approval,) = said
        assert approval.startswith("🔔 <b>Bid #1 for truck 101: $2,900</b>")
        assert "To: loads@quillstone-logistics.example" in approval
        assert (
            "Rate: $2,900.00 all in" in approval and "Carrier: Pine Road Trucking LLC" in approval
        )
        assert outbox(world).outbox == []  # nothing goes out before the approval
        approve_card = last_card(world)
        assert [label for label, _ in world.telegram.buttons(approve_card)] == [
            "✅ Approve", "❌ Reject"
        ]  # fmt: skip
        said = await press(world, ANNA, approve_card, "✅ Approve")
        (mail,) = outbox(world).outbox
        assert mail.to == ["loads@quillstone-logistics.example"]
        assert (
            mail.subject == "Truck for your load #SB-1001: Savannah, GA → Dallas, TX, pickup 12/14"
        )
        assert "unit 101, 53' Dry van, empty in Savannah, GA" in mail.body_text
        assert "Carrier: Pine Road Trucking LLC (MC 223344, DOT 3344556)" in mail.body_text
        assert said[-1].startswith("✉️ Bid #1 sent: $2,900 to loads@quillstone-logistics.example")
        (item,) = world.db.open_availabilities("test")
        (bid,) = world.db.availability_extra("test", item.id)["bids"]
        assert (bid["match_id"], bid["amount"], bid["broker_mc"]) == (
            "mockboard:SB-1001", "2900", "614402"
        )  # fmt: skip
        link = world.db.link_of("test", [mail.message_id or ""])
        assert link is not None and (link.load_id, link.purpose) == (
            item.id, "bid:mockboard:SB-1001"
        )  # fmt: skip
        # the same button again, or the same load from a fresh list: no second email
        await press(world, ANNA, card, "✉️ Bid #1")
        assert callback_answers(world)[-1] == "Already pressed"
        await press(world, ANNA, card, "🔄 Refresh")
        said = await press(world, ANNA, last_card(world), "✉️ Bid #1")
        assert said == ["A bid on #1 (Savannah, GA → Dallas, TX) was sent already."]
        assert len(outbox(world).outbox) == 1


async def test_a_rejected_bid_is_not_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        await press(world, ANNA, await free_101(world), "✉️ Bid #2")
        said = await press(world, ANNA, last_card(world), "❌ Reject")
        assert said == ["✖ Bid #2 not sent (rejected by Anna in Telegram)."]
        assert outbox(world).outbox == []


async def test_refresh_makes_a_new_list_and_old_buttons_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        first = await free_101(world)
        said = await press(world, BORIS, first, "🔄 Refresh")
        assert callback_answers(world)[-1] == "🔄 Looking again"
        assert said[0].startswith("🚚 <b>Truck 101")
        second = last_card(world)
        assert str(second["chat_id"]) == str(ANNA)  # still to whoever marked it free
        assert dict(world.telegram.buttons(second))["✉️ Bid #1"].startswith("tk:av_")
        assert dict(world.telegram.buttons(second))["✉️ Bid #1"].endswith(":2:bid:1")
        said = await press(world, ANNA, first, "✉️ Bid #3")
        assert said == ["That list was replaced by a newer one: use the new card."]
        assert outbox(world).outbox == []


async def test_done_and_busy_end_the_truck_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        card = await free_101(world)
        said = await press(world, ANNA, card, "✖ Done")
        assert said == ["⚪ Truck 101 is no longer free in Savannah, GA (by Anna)."]
        edited = world.telegram.sent("editMessageText")[-1]
        assert edited["text"].endswith("✖ Done by Anna")
        assert world.db.open_availabilities("test") == []
        await press(world, ANNA, card, "✉️ Bid #1")
        assert callback_answers(world)[-1] == "Truck 101 is no longer free"
        # /busy: the run ends without a second word
        card = await free_101(world)
        said = [m["text"] for m in await say(world, ANNA, "/busy 101")]
        assert said == ["⚪ Truck 101 is no longer free."]
        before = len(messages(world))
        await world.worker.events_pass()
        assert texts(world, before) == []
        run = await world.worker.flow.status(world.worker.flow.thread_for(card_av(card)))
        assert run is not None and run.status == "finished"


def card_av(card: dict[str, Any]) -> str:
    data = next(d for label, d in card_buttons(card) if label == "🔄 Refresh")
    return data.split(":")[1]


def card_buttons(card: dict[str, Any]) -> list[tuple[str, str]]:
    import json

    markup = json.loads(card.get("reply_markup") or '{"inline_keyboard": []}')
    return [(b["text"], b["callback_data"]) for row in markup["inline_keyboard"] for b in row]


async def test_free_again_replaces_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        first = await free_101(world)
        await say(world, ANNA, "/free 101 Brunswick, GA 12/14 08:00")
        await world.worker.events_pass()
        old = await world.worker.flow.status(world.worker.flow.thread_for(card_av(first)))
        assert old is not None and old.status == "finished"
        await press(world, ANNA, first, "✉️ Bid #1")
        assert callback_answers(world)[-1] == "Truck 101 is no longer free"


async def test_strangers_cannot_press_truck_buttons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        card = await free_101(world)
        assert await press(world, STRANGER, card, "✉️ Bid #1") == []
        assert callback_answers(world)[-1] == "You are not on the dispatcher list"


async def test_with_auto_bids_one_press_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policies = {"default_external": "approve", "actions": {"bid_load": {"mode": "auto"}}}
    async with truck_world(tmp_path, monkeypatch, policies=policies) as world:
        said = await press(world, ANNA, await free_101(world), "✉️ Bid #2")
        assert said[-1].startswith("✉️ Bid #2 sent: $760 to loads@fernhollow-freight.example")
        assert len(outbox(world).outbox) == 1


async def test_the_policy_sees_the_computed_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = [{"arg": "all_in_rpm", "op": "lt", "value": 2.5}]
    policies = {"default_external": "approve",
                "actions": {"bid_load": {"mode": "auto", "deny_if": rules}}}  # fmt: skip
    async with truck_world(tmp_path, monkeypatch, policies=policies) as world:
        card = await free_101(world)
        said = await press(world, ANNA, card, "✉️ Bid #3")  # all-in $2.21 from Jacksonville
        assert said[0].startswith("⛔ Bid #3 (Jacksonville, FL → Charlotte, NC) not sent: company")
        assert outbox(world).outbox == []
        said = await press(world, ANNA, card, "✉️ Bid #1")
        assert said[-1].startswith("✉️ Bid #1 sent")
        decisions = [
            e for e in world.db.audit_log("test").entries() if e.event == "policy.decision"
        ]
        assert [e.data["mode"] for e in decisions if e.data.get("tool") == "bid_load"] == [
            "deny", "auto"
        ]  # fmt: skip


async def test_a_load_without_an_email_is_booked_by_phone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = seeded_board()
    board["options"]["matches"] = [
        {**m, "contact_email": None} if m["external_id"] == "SB-1001" else m
        for m in board["options"]["matches"]
    ]
    async with truck_world(tmp_path, monkeypatch, providers=ports(loadboard=[board])) as world:
        said = await press(world, ANNA, await free_101(world), "✉️ Bid #1")
        assert said == [
            "📞 #1 Savannah, GA → Dallas, TX: Quillstone Logistics posted no email; call "
            "(555) 013-1001. Booked by phone: /booked 101 #1 &lt;rate&gt;."
        ]


async def test_old_marks_expire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:
        await free_101(world)
        (item,) = world.db.open_availabilities("test")
        start = max(item.available_from, item.created_at)
        assert await world.worker.availability_pass(start + timedelta(hours=47)) == 0
        before = len(messages(world))
        assert await world.worker.availability_pass(start + timedelta(hours=49)) == 1
        (notice,) = texts(world, before)
        assert notice.startswith("⌛ Truck 101 was marked free in Savannah, GA 48 h ago")
        assert world.db.availability("test", item.id).status == "expired"  # type: ignore[union-attr]
        await world.worker.events_pass()
        assert texts(world, before + 1) == []


# --- the broker's answers: a rate confirmation books the truck ---------------------------

RATE_CON = golden("rate_confirmation_dispatch_anon")["expected"]
BROKER = "loads@quillstone-logistics.example"


REVISED = {**RATE_CON, "stops": [
    {**RATE_CON["stops"][0], "appointment_local": "2026-12-14T10:00"}, RATE_CON["stops"][1]],
    "linehaul_rate_usd": 3000.0}  # fmt: skip


def ratecon_models() -> dict[str, Any]:
    """Offline models, with the extraction reading the rate confirmation as its golden
    (a revised one when the email says so)."""

    def read(text: str) -> dict[str, Any]:
        return REVISED if "REVISED" in text else RATE_CON

    def factory(agent: str) -> Any:
        if agent == "extraction":
            return scripted_model(extraction_script(read))
        return offline_model_factory(agent)

    return {"model_factory": factory}


def broker_mail(
    body: str, *, n: int = 1, subject: str | None = None, answers: str | None = None
) -> MailMessage:
    return MailMessage(
        message_id=f"<broker-{n}@quillstone-logistics.example>",
        sender=BROKER,
        subject=subject or "Rate Confirmation - Load QL-48213",
        body_text=body,
        received_at=NOW,
        in_reply_to=answers,
        references=[answers] if answers else [],
    )


def rate_con_text(*, carrier_line: bool = True) -> str:
    _, _, body = fixture_text("rate_confirmation_dispatch_anon.txt").partition("\n\n")
    if not carrier_line:
        body = "\n".join(x for x in body.splitlines() if not x.startswith("Carrier:"))
    return body


async def the_load(world: World, shipment_id: str = "QL-48213") -> Load:
    storage = world.worker.flow.providers.storage
    (load,) = await storage.find(LoadQuery(shipment_id=shipment_id))
    return load


async def bid_1(world: World) -> tuple[str, str]:
    """Truck 101 free in Savannah with bid #1 sent: (its availability id, the bid's id)."""
    card = await free_101(world)
    await press(world, ANNA, card, "✉️ Bid #1")
    await press(world, ANNA, last_card(world), "✅ Approve")
    (bid,) = outbox(world).outbox
    return card_av(card), bid.message_id or ""


async def mail_in(world: World, msg: MailMessage) -> list[str]:
    before = len(messages(world)), len(world.telegram.sent("sendDocument"))
    await world.worker.handle_email(msg)
    await world.worker.events_pass()
    said = texts(world, before[0])
    return said + [d["caption"] for d in world.telegram.sent("sendDocument")[before[1] :]]


async def runs(world: World, *subjects: str) -> list[tuple[str, list[str]]]:
    flow = world.worker.flow
    found = [await flow.status(flow.thread_for(s)) for s in subjects]
    return [(r.status, r.waiting_for) if r else ("none", []) for r in found]


async def test_a_rate_con_answering_our_bid_books_the_truck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        av, bid = await bid_1(world)
        said = await mail_in(world, broker_mail(rate_con_text(carrier_line=False), answers=bid))
        load = await the_load(world)
        assert load.status is LoadStatus.BOOKED and load.direction is Direction.CARRIER
        assert load.truck is not None and load.truck.unit_number == "101"
        assert load.truck.availability_id == av and load.truck.carrier_mc == "223344"
        assert load.carrier is not None and load.carrier.name == "Pine Road Trucking LLC"
        assert load.carrier.rate == Decimal("2900") and load.assigned_dispatcher == "Anna"
        item = world.db.availability("test", av)
        assert item is not None and (item.status, item.load_id) == ("booked", load.id)
        caption = next(s for s in said if s.startswith("🚚"))
        assert "Rate confirmation" in caption and "🚛 Truck 101 · Pine Road Trucking LLC" in caption
        assert await runs(world, av, load.id) == [
            ("finished", []), ("waiting", ["dispatched", "rate_con"])
        ]  # fmt: skip
        (booked,) = [e for e in world.db.audit_log("test").entries() if e.event == "truck.booked"]
        assert booked.data["how"] == "an answer to our bid"


async def test_without_the_thread_the_carrier_mc_and_our_bid_find_the_truck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        av, _ = await bid_1(world)
        await mail_in(world, broker_mail(rate_con_text()))  # MC 223344: trucks 101 and 102
        load = await the_load(world)
        assert load.truck is not None and load.truck.availability_id == av
        (booked,) = [e for e in world.db.audit_log("test").entries() if e.event == "truck.booked"]
        assert booked.data["how"] == "MC 223344 and our bid"


async def test_without_the_thread_or_mc_our_bid_to_the_broker_finds_the_truck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        av, _ = await bid_1(world)
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False)))
        load = await the_load(world)
        assert load.truck is not None and load.truck.availability_id == av
        (booked,) = [e for e in world.db.audit_log("test").entries() if e.event == "truck.booked"]
        assert booked.data["how"] == "our bid to this broker on this pickup"


async def test_a_rate_con_nothing_matches_asks_which_truck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        await free_101(world)  # free, but no bid went out
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False)))
        load = await the_load(world)
        assert load.status is LoadStatus.PARSED and load.truck is None
        card = last_card(world)
        assert card["text"].startswith("🚛 <b>Which truck is rate confirmation QL-48213 for?</b>")
        assert [label for label, _ in world.telegram.buttons(card)] == [
            "🚛 101 · Savannah, GA", "🚛 102", "🚛 201", "✖ Not ours"
        ]  # fmt: skip
        said = await press(world, BORIS, card, "🚛 101 · Savannah, GA")
        assert callback_answers(world)[-1] == "🚛 Truck 101"
        assert world.telegram.sent("editMessageText")[-1]["text"].endswith("🚛 Truck 101 (Boris)")
        instructions, summary = said
        assert instructions.startswith("📋 <b>Instructions for truck 101 · Mike</b>")
        assert summary == (
            "Shipment QL-48213: booked · truck 101 · carrier Pine Road Trucking LLC "
            "(MC 223344, DOT 3344556) at $2,900.00"
        )
        load = await the_load(world)
        assert load.status is LoadStatus.BOOKED and load.truck is not None
        assert load.truck.unit_number == "101" and load.truck.availability_id is not None
        assert world.db.open_availabilities("test") == []
        await press(world, ANNA, card, "✖ Not ours")
        assert callback_answers(world)[-1] == "Settled already"


async def test_a_rate_con_that_is_not_ours_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False)))
        said = await press(world, ANNA, last_card(world), "✖ Not ours")
        assert said == ["Shipment QL-48213: cancelled"]
        assert world.telegram.sent("editMessageText")[-1]["text"].endswith("✖ Not ours (Anna)")
        assert (await the_load(world)).status is LoadStatus.CANCELLED


async def test_a_load_booked_by_phone_is_completed_by_its_rate_con(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        av = card_av(await free_101(world))
        said = [m["text"] for m in await say(world, ANNA, "/booked 101 #1 2850")]
        assert said == [
            "📞 Truck 101 booked by phone: #1 Savannah, GA → Dallas, TX, pickup 12/14, $2,850 "
            "(Quillstone Logistics). The broker's rate confirmation completes the load: have "
            "it sent to the dispatch mailbox."
        ]
        await world.worker.events_pass()
        assert not any(t.startswith("📋") for t in texts(world))  # only cities known yet
        storage = world.worker.flow.providers.storage
        (phone,) = await storage.find(LoadQuery(statuses=[LoadStatus.BOOKED]))
        assert phone.refs.shipment_id is None and phone.refs.extra["board_id"] == "SB-1001"
        assert phone.truck is not None and phone.truck.availability_id == av
        assert phone.carrier is not None and phone.carrier.rate == Decimal("2850")
        assert await runs(world, av, phone.id) == [
            ("finished", []), ("waiting", ["dispatched", "rate_con"])
        ]  # fmt: skip
        # its rate confirmation comes later, outside any thread
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False)))
        done = await storage.get(phone.id)
        assert done.refs.shipment_id == "QL-48213" and done.status is LoadStatus.BOOKED
        assert done.origin is not None and done.origin.facility.name == "Coastal Paper Co"
        assert done.carrier is not None and done.carrier.rate == Decimal("2900")
        assert done.source is not None and done.refs.extra["board_id"] == "SB-1001"
        (copy,) = await storage.find(LoadQuery(statuses=[LoadStatus.CANCELLED]))
        assert copy.refs.extra["rate_con_of"] == phone.id
        assert await runs(world, phone.id) == [("waiting", ["dispatched", "rate_con"])]
        # now the driver's instructions, from the rate confirmation (not our phone notes)
        instructions = last_card(world)["text"]
        assert instructions.startswith("📋 <b>Instructions for truck 101 · Mike</b> · load QL-")
        assert "Coastal Paper Co" in instructions and "by phone" not in instructions
        assert done.notes is not None and "by phone" not in done.notes
        events = [e for e in world.db.audit_log("test").entries() if e.event == "event.delivered"]
        assert [e.data["kind"] for e in events if e.data["load_id"] == phone.id] == ["rate_con"]


async def test_booked_by_phone_mistakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with truck_world(tmp_path, monkeypatch) as world:

        async def answer(text: str, user: int = ANNA) -> str:
            (said,) = await say(world, user, text)
            return str(said["text"])

        assert (await answer("/booked 101 2850")).startswith("Usage: /booked &lt;unit&gt; #")
        no_truck = "No truck 999 in the fleet: /fleet lists them."
        assert await answer("/booked 999 #1 2850") == no_truck
        assert await answer("/booked 101 #1 2850") == "Truck 101 is not marked free."
        await free_101(world)
        assert await answer("/booked 101 #9 2850") == "Truck 101 has no #9 on its list."
        assert await answer("/booked 101 #1 2850", STRANGER) == "Only dispatchers can book trucks."


async def test_other_answers_to_a_bid_go_to_its_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        _, bid = await bid_1(world)
        reply = ("Thanks. Can you do $2,700 all in? Send your insurance cert too.\n\n"
                 "On Sat, Dec 12, 2026 Acme Freight wrote:\n> Truck for your load")  # fmt: skip
        subject = "Re: Truck for your load #SB-1001"
        said = await mail_in(world, broker_mail(reply, n=2, subject=subject, answers=bid))
        assert said[0].startswith(
            f"📨 {BROKER} answered our bid #1 for truck 101 (Savannah, GA → Dallas, TX, "
            f"$2,900): {subject}\nThanks. Can you do $2,700 all in? Send your insurance cert too."
        )
        assert "Acme Freight wrote" not in said[0]
        assert str(messages(world)[-1]["chat_id"]) == str(ANNA)
        storage = world.worker.flow.providers.storage
        assert await storage.find(LoadQuery()) == []  # no load from a question


async def test_without_a_place_the_eld_says_where_the_truck_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eld = [{"provider": "mock", "options": {"vehicles": {"veh-101": "Savannah, GA"}}}]
    async with truck_world(tmp_path, monkeypatch, providers=ports(eld=eld)) as world:
        said = [m["text"] for m in await say(world, ANNA, "/free 101 12/14 08:00")]
        assert said[0] == (
            "🟢 Truck 101 is free in Savannah, GA (by its ELD), 12/14 08:00 EST. Looking for loads…"
        )
        assert said[1].startswith("🚚 <b>Truck 101 (53' Dry van)</b>")
        # truck 201 has no ELD vehicle
        (answer,) = [m["text"] for m in await say(world, ANNA, "/free 201")]
        assert answer == (
            "Truck 201 has no ELD position: say where it is, e.g. /free 201 Savannah, GA."
        )


async def test_a_revised_rate_con_moves_the_booked_load_and_keeps_the_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        _, bid = await bid_1(world)
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False), answers=bid))
        pdf = Attachment(filename="QL-48213-rev.pdf", mime_type="application/pdf",
                         content=b"%PDF-1.4 revised")  # fmt: skip
        revised = broker_mail("REVISED " + rate_con_text(carrier_line=False), n=3,
                              answers=bid).model_copy(update={"attachments": [pdf]})  # fmt: skip
        said = await mail_in(world, revised)
        assert said[0] == (
            "♻️ Load QL-48213 updated from a new email: pickup Mon 12/14 08:00 → Mon 12/14 "
            "10:00; linehaul $2,900.00 → $3,000.00 (not changed: settle it with the broker)"
        )
        load = await the_load(world)
        assert load.status is LoadStatus.BOOKED and load.truck is not None
        assert load.origin is not None and load.origin.appointment is not None
        assert f"{load.origin.appointment.start:%H:%M}" == "10:00"
        assert load.rates.linehaul == Decimal("2900")
        assert load.carrier is not None and load.carrier.rate == Decimal("2900")
        kinds = [d.kind for d in load.documents]
        assert "rate_confirmation" in kinds and kinds.count("load_sheet") == 2


# --- truck_dispatch.mode: agent ------------------------------------------------------------


def judged(world: World) -> list[dict[str, Any]]:
    return [e.data for e in world.db.audit_log("test").events("truck_dispatch.judged")]


def picked(card_text: str) -> list[str]:
    return [line[3:].split("</b>")[0] for line in card_text.splitlines() if line.startswith("<b>#")]


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_in_agent_mode_the_dispatch_agent_orders_the_card(
    runtime: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = {
        "truck_dispatch": {"mode": "agent"},
        "agent_runtime_overrides": {"truck_dispatch": runtime},
    }
    async with truck_world(tmp_path, monkeypatch, **on) as world:
        assert world.worker.flow.runtimes["truck_dispatch"] == runtime
        card = await free_101(world)
        text = card["text"]
        assert text.splitlines()[2] == (
            "11 loads found, 5 set aside: the dispatch agent's picks, best first."
        )
        # the offline agent: what fits the truck, best all-in $/mile first
        assert picked(text) == [
            "#1 Savannah, GA → Dallas, TX", "#2 Hinesville, GA → Atlanta, GA",
            "#3 Savannah, GA → Nashville, TN", "#4 Savannah, GA → Miami, FL",
            "#5 Jacksonville, FL → Charlotte, NC",
        ]  # fmt: skip
        assert "💬 Savannah, GA → Dallas, TX: $2.87/mi all-in" in text
        (verdict,) = judged(world)
        assert verdict["verdict"] == "right" and verdict["unit"] == "101"
        assert verdict["got"].startswith("mockboard:SB-1001, mockboard:SB-1002, mockboard:SB-1005")
        (item,) = world.db.open_availabilities("test")
        kept = world.db.availability_extra("test", item.id)["shortlist"]
        assert kept["by"] == "agent" and kept["rules_order"][2] == "mockboard:SB-1003"
        said = await press(world, ANNA, card, "✉️ Bid #3")  # the agent's #3, the code's bid
        assert said[0].startswith("🔔 <b>Bid #3 for truck 101: $1,200</b>")
        assert "Savannah, GA → Nashville, TN" in said[0]


async def test_a_dispatch_agent_list_that_breaks_a_rule_is_trimmed_and_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_evals import lazy  # the highest posted rates, whatever the truck

    async with truck_world(tmp_path, monkeypatch, truck_dispatch={"mode": "agent"},
                           flow={"model_factory": lazy}) as world:  # fmt: skip
        said = await say(world, ANNA, "/free 101 Savannah, GA 12/14 08:00")
        free, warning, card = said
        assert free["text"].startswith("🟢 Truck 101 is free")
        assert str(warning["chat_id"]) == str(ANNA)
        assert warning["text"].startswith(
            "⚠️ Truck 101: the dispatch agent picked loads that break a rule (mockboard:SB-2005 "
            "cannot deliver by 12/15 (there 12/17 22:00); mockboard:SB-2002 broker MC 689930: "
            "authority not active;"
        )
        assert (
            "the rules: first pick one of mockboard:SB-1001, mockboard:SB-1002, "
            in (warning["text"])
        )
        assert "It said: “Proposed for the card: #1 mockboard:SB-2005" in warning["text"]
        text = card["text"]
        assert picked(text) == ["#1 Savannah, GA → Dallas, TX"]  # the one it may bid on
        assert (
            "ℹ️ the agent's pick Savannah, GA → Los Angeles, CA: cannot deliver by 12/15 "
            "(there 12/17 22:00), left out" in text
        )
        assert [label for label, _ in world.telegram.buttons(card)] == [
            "✉️ Bid #1", "🔄 Refresh", "✖ Done"
        ]  # fmt: skip
        assert [v["verdict"] for v in judged(world)] == ["excluded"]
        # 🔄 asks the agent again: a new list, judged and told again
        said = await press(world, ANNA, card, "🔄 Refresh")
        assert said[0].startswith("⚠️ Truck 101: the dispatch agent picked loads")
        assert said[1].startswith("🚚 <b>Truck 101")
        assert [v["verdict"] for v in judged(world)] == ["excluded", "excluded"]


def model_down(agent: str) -> BaseChatModel:
    if agent == "truck_dispatch":

        def script(messages: list[BaseMessage]) -> AIMessage:
            raise ConnectionError("model down")

        return scripted_model(script)
    return offline_model_factory(agent)


def api_down(turns: list[Turn]) -> Action:
    raise ConnectionError("model down")


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_when_the_dispatch_agent_fails_the_card_shows_the_rules_list(
    runtime: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeAnthropicAPI(scenarios={**SCENARIOS, "truck_dispatch": api_down})
    flow = {"model_factory": model_down, "anthropic_client": fake.client()}
    on = {
        "truck_dispatch": {"mode": "agent"},
        "agent_runtime_overrides": {"truck_dispatch": runtime},
    }
    async with truck_world(tmp_path, monkeypatch, flow=flow, **on) as world:
        _, warning, card = await say(world, ANNA, "/free 101 Savannah, GA 12/14 08:00")
        assert warning["text"].startswith("⚠️ Truck 101: the dispatch agent failed (")
        assert warning["text"].endswith("); the card shows the rules' list.")
        text = card["text"]
        assert text.splitlines()[2] == "11 loads found, 5 set aside: best first."
        assert picked(text)[2] == "#3 Jacksonville, FL → Charlotte, NC"  # the rules' order
        assert "ℹ️ the dispatch agent failed: the rules' list" in text
        (verdict,) = judged(world)
        assert verdict["verdict"] == "failed"
        assert "ConnectionError" in verdict["got"]  # the SDK's APIConnectionError on anthropic
        said = await press(world, ANNA, card, "✉️ Bid #1")  # the bids work as ever
        assert said[0].startswith("🔔 <b>Bid #1 for truck 101: $2,900</b>")
