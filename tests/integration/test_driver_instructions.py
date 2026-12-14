"""The driver's instructions once a truck of ours is booked: forwarded by the dispatcher
(DISPATCH_DRIVER_MESSAGES=dispatcher) or sent by the bot after an approval (=driver)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dispatch.adapters.messaging.telegram import escape
from dispatch.domain import LoadStatus
from tests.conftest import DRIVER_MIKE
from tests.integration.test_truck_run import (
    BROKER,
    bid_1,
    broker_mail,
    callback_answers,
    last_card,
    mail_in,
    messages,
    press,
    rate_con_text,
    ratecon_models,
    runs,
    say,
    the_load,
    truck_world,
)
from tests.integration.test_worker import ANNA, BORIS, STRANGER, World

INSTRUCTIONS = """Load QL-48213 · truck 101
Broker: Quillstone Logistics
Dry van · Paper rolls · 38,000 lbs

1. PICKUP · Mon 12/14 08:00 EST
Coastal Paper Co
Savannah, GA 31408

2. DELIVERY · Wed 12/16 10:00 CST
Lone Star Distribution
Dallas, TX 75212

Pickup number: PU-5521
Notes:
- Pickup number PU-5521 is required at the gate
- Detention after 2 hours free
- Driver must keep tracking on until delivery"""
SIGN = f"✍️ Sign the rate confirmation and send it back to {BROKER}, if not done yet."
DISPATCHED = (
    "Shipment QL-48213: dispatched · truck 101 · carrier Pine Road Trucking LLC "
    "(MC 223344, DOT 3344556) at $2,900.00"
)
DRIVER_MODE = {"driver_messages": "driver", "show_rate": True}


async def booked_on_bid(world: World) -> dict[str, Any]:
    """Truck 101 bid on and booked by the broker's rate confirmation: the last card."""
    _, bid = await bid_1(world)
    await mail_in(world, broker_mail(rate_con_text(carrier_line=False), answers=bid))
    return last_card(world)


def to_mike(world: World) -> list[str]:
    return [m["text"] for m in messages(world) if str(m["chat_id"]) == str(DRIVER_MIKE)]


def audit(world: World, event: str) -> list[dict[str, Any]]:
    return [e.data for e in world.db.audit_log("test").entries() if e.event == event]


async def test_the_dispatcher_forwards_the_instructions_and_presses_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        card = await booked_on_bid(world)
        load = await the_load(world)
        assert str(card["chat_id"]) == str(ANNA)  # who marked the truck free
        assert card["text"] == "\n".join(
            [
                "📋 <b>Instructions for truck 101 · Mike</b> · load QL-48213",
                "Forward them to the driver, then press ✅ Sent.",
                f"<pre>{escape(INSTRUCTIONS)}</pre>",
                escape(SIGN),
            ]
        )
        assert world.telegram.buttons(card) == [("✅ Sent", f"dd:{load.id}")]
        assert to_mike(world) == []  # the bot does not write to drivers in this mode
        assert await runs(world, load.id) == [("waiting", ["dispatched", "rate_con"])]

        said = await press(world, BORIS, card, "✅ Sent")
        assert callback_answers(world)[-1] == "✅ Dispatched"
        assert world.telegram.sent("editMessageText")[-1]["text"].endswith("✅ Sent by Boris")
        assert said == [DISPATCHED]
        assert (await the_load(world)).status is LoadStatus.DISPATCHED
        assert await runs(world, load.id) == [("finished", [])]
        await press(world, ANNA, card, "✅ Sent")
        assert callback_answers(world)[-1] == "The load is dispatched already"
        await press(world, STRANGER, card, "✅ Sent")
        assert callback_answers(world)[-1] == "You are not on the dispatcher list"


async def test_dispatched_by_command_settles_the_instructions_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(tmp_path, monkeypatch, flow=ratecon_models()) as world:
        card = await booked_on_bid(world)
        (said,) = await say(world, ANNA, "/dispatched QL-48213")
        assert said["text"] == "🚚 Load QL-48213 goes to dispatched."
        await world.worker.events_pass()
        assert (await the_load(world)).status is LoadStatus.DISPATCHED
        await press(world, BORIS, card, "✅ Sent")
        assert callback_answers(world)[-1] == "The load is dispatched already"


async def test_the_bot_sends_the_instructions_to_the_driver_after_an_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(
        tmp_path, monkeypatch, flow=ratecon_models(), truck_dispatch=DRIVER_MODE
    ) as world:
        card = await booked_on_bid(world)
        load = await the_load(world)
        assert str(card["chat_id"]) == str(ANNA)
        text = card["text"]
        assert text.splitlines()[0] == (
            "🔔 <b>Send the instructions to truck 101 · Mike?</b> · load QL-48213"
        )
        # the rate only because show_rate is on
        assert f"<pre>{escape(INSTRUCTIONS)}\n\nRate: $2,900.00</pre>" in text
        assert text.endswith(escape(SIGN)) and str(DRIVER_MIKE) not in text
        assert [label for label, _ in world.telegram.buttons(card)] == ["✅ Approve", "❌ Reject"]
        assert load.status is LoadStatus.BOOKED and to_mike(world) == []

        said = await press(world, ANNA, card, "✅ Approve")
        assert to_mike(world) == [escape(INSTRUCTIONS + "\n\nRate: $2,900.00")]
        assert said[1:] == [
            "📲 Load QL-48213: the instructions went to Mike (truck 101) in Telegram.",
            DISPATCHED,
        ]
        assert (await the_load(world)).status is LoadStatus.DISPATCHED
        assert await runs(world, load.id) == [("finished", [])]
        (sent,) = [e for e in audit(world, "tool.executed") if e["tool"] == "dispatch_driver"]
        assert (sent["status"], sent["args"]) == ("success", {"load_id": load.id})
        (decided,) = [e for e in audit(world, "approval.decision")
                      if e["tool"] == "dispatch_driver"]  # fmt: skip
        assert decided["decision"] == "approve"
        everything = str([e.data for e in world.db.audit_log("test").entries()])
        assert str(DRIVER_MIKE) not in everything  # the driver's chat stays in the fleet


async def test_rejected_instructions_go_to_the_dispatcher_to_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(
        tmp_path, monkeypatch, flow=ratecon_models(), truck_dispatch=DRIVER_MODE
    ) as world:
        await press(world, ANNA, await booked_on_bid(world), "❌ Reject")
        card = last_card(world)
        assert card["text"].splitlines()[:2] == [
            "📋 <b>Instructions for truck 101 · Mike</b> · load QL-48213",
            "Not sent to the driver: rejected by Anna in Telegram.",
        ]
        assert to_mike(world) == []
        load = await the_load(world)
        assert load.status is LoadStatus.BOOKED
        assert await runs(world, load.id) == [("waiting", ["dispatched", "rate_con"])]
        assert await press(world, ANNA, card, "✅ Sent") == [DISPATCHED]


async def test_a_driver_who_never_wrote_to_the_bot_gets_them_from_the_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policies = {"default_external": "approve", "actions": {"dispatch_driver": {"mode": "auto"}}}
    async with truck_world(
        tmp_path, monkeypatch, flow=ratecon_models(), truck_dispatch=DRIVER_MODE,
        policies=policies,
    ) as world:  # fmt: skip
        world.telegram.never_started.add(str(DRIVER_MIKE))
        card = await booked_on_bid(world)  # auto: no approval card
        assert card["text"].splitlines()[:2] == [
            "📋 <b>Instructions for truck 101 · Mike</b> · load QL-48213",
            "Not sent to the driver: Telegram did not deliver them (Telegram sendMessage: "
            "Forbidden: bot can't initiate conversation with a user); Mike has to write "
            "/start to the bot once.",
        ]
        (tried,) = [e for e in audit(world, "tool.executed") if e["tool"] == "dispatch_driver"]
        assert tried["status"] == "error"
        assert (await the_load(world)).status is LoadStatus.BOOKED


async def test_a_driver_without_telegram_gets_them_from_the_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with truck_world(
        tmp_path, monkeypatch, flow=ratecon_models(), truck_dispatch=DRIVER_MODE
    ) as world:
        await mail_in(world, broker_mail(rate_con_text(carrier_line=False)))
        await press(world, BORIS, last_card(world), "🚛 201")  # “Which truck?”
        card = last_card(world)
        assert card["text"].splitlines()[:2] == [
            "📋 <b>Instructions for truck 201 · Omar</b> · load QL-48213",
            "Not sent to the driver: Omar has no Telegram id in the fleet.",
        ]
        assert [label for label, _ in world.telegram.buttons(card)] == ["✅ Sent"]
