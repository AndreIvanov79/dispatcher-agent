"""Postings after the first post: a new rate, taking them down, and when they must go."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from dispatch.adapters.mock.loadboard import MockLoadBoard
from dispatch.config import TenantConfig
from dispatch.domain import Load, LoadPosting, LoadStatus, TimeWindow, transition
from dispatch.extraction import run_template_parsers
from dispatch.extraction.mapping import to_load
from dispatch.ports.base import Port
from dispatch.postings import pickup_date_passed, take_down, why_take_down
from dispatch.registry import Providers, build_providers
from dispatch.testing.scenarios import CallTool, Reply, Turn, loadboard
from dispatch.tools.base import Tool, ToolError
from dispatch.tools.catalog import build_tools
from tests.conftest import fixture_text, make_config

EASTERN = timezone(timedelta(hours=-5))


def accepted(tenant: str = "test") -> Load:
    parsed = run_template_parsers(fixture_text("tender_starred_anon.txt"))
    assert parsed is not None
    load = to_load(parsed[1], tenant_id=tenant)
    for status in (LoadStatus.PARSED, LoadStatus.PRICED, LoadStatus.TENDER_ACCEPTED):
        load = transition(load, status)
    return load


def tools_for(providers: Providers, config: TenantConfig) -> dict[str, Tool]:
    names = ["post_load", "update_posting", "remove_postings"]
    return {t.name: t for t in build_tools(providers, config, names)}


@pytest.fixture
def two_boards() -> TenantConfig:
    boards = [{"provider": "mock", "options": {"board_name": name}} for name in ("dat", "ts")]
    return make_config(providers={"loadboard": boards, "mail": [{"provider": "mock"}]})


async def test_a_new_rate_reaches_every_live_posting(two_boards: TenantConfig) -> None:
    providers = build_providers(two_boards)
    tools = tools_for(providers, two_boards)
    load = await providers.storage.upsert(accepted())
    await tools["post_load"].run({"load_id": load.id, "rate": 732})

    result = json.loads(await tools["update_posting"].run({"load_id": load.id, "rate": 780}))

    assert [p["board"] for p in result["updated"]] == ["dat", "ts"] and result["problems"] == []
    stored = await providers.storage.get(load.id)
    assert [(p.board, p.rate) for p in stored.postings] == [("dat", 780), ("ts", 780)]
    for board in providers.all(Port.LOADBOARD):
        assert isinstance(board, MockLoadBoard)
        assert [p.rate for p in board.postings.values()] == [Decimal(780)]


async def test_posting_again_does_not_make_a_second_copy(two_boards: TenantConfig) -> None:
    providers = build_providers(two_boards)
    tools = tools_for(providers, two_boards)
    load = await providers.storage.upsert(accepted())
    await tools["post_load"].run({"load_id": load.id, "rate": 732})
    with pytest.raises(ToolError, match="already live on dat, ts: change the rate with update"):
        await tools["post_load"].run({"load_id": load.id, "rate": 750})
    dat, ts = providers.all(Port.LOADBOARD)
    assert (dat.count("post_load"), ts.count("post_load")) == (1, 1)


async def test_a_posting_gone_from_the_board_is_marked_and_reported(
    two_boards: TenantConfig,
) -> None:
    providers = build_providers(two_boards)
    tools = tools_for(providers, two_boards)
    load = await providers.storage.upsert(accepted())
    await tools["post_load"].run({"load_id": load.id, "rate": 732})
    dat, _ = providers.all(Port.LOADBOARD)
    dat.postings.clear()  # expired on the board

    result = json.loads(await tools["update_posting"].run({"load_id": load.id, "rate": 780}))

    assert [p["board"] for p in result["updated"]] == ["ts"]
    assert result["problems"] == ["dat: posting dat-00001 is no longer live"]
    stored = await providers.storage.get(load.id)
    assert [(p.board, p.status) for p in stored.postings] == [("dat", "expired"), ("ts", "active")]


async def test_taking_down_is_safe_to_repeat(two_boards: TenantConfig) -> None:
    providers = build_providers(two_boards)
    tools = tools_for(providers, two_boards)
    load = await providers.storage.upsert(accepted())
    await tools["post_load"].run({"load_id": load.id, "rate": 732})
    dat, ts = providers.all(Port.LOADBOARD)
    ts.postings.clear()  # already gone there: still counts as down

    result = json.loads(await tools["remove_postings"].run({"load_id": load.id}))

    assert result == {"load_id": load.id, "removed": ["dat dat-00001", "ts ts-00001"],
                      "problems": []}  # fmt: skip
    again = await take_down(providers, await providers.storage.get(load.id))
    assert again.changed == [] and dat.count("remove_posting") == 1
    with pytest.raises(ToolError, match="no live postings; post it with post_load"):
        await tools["update_posting"].run({"load_id": load.id, "rate": 780})


async def test_a_new_rate_is_approved_and_checked_like_a_post(config: TenantConfig) -> None:
    providers = build_providers(config)
    (update,) = build_tools(providers, config, ["update_posting"])
    assert update.external
    load = accepted().model_copy(update={"pricing": None})
    await providers.storage.upsert(load)
    assert update.policy_args is not None
    assert await update.policy_args({"load_id": load.id, "rate": 800}) == {}  # no price check


def _pickup(load: Load, start: datetime) -> Load:
    origin = load.stops[0].model_copy(update={"appointment": TimeWindow(start=start)})
    return load.model_copy(update={"stops": [origin, *load.stops[1:]]})


def test_postings_come_down_when_the_load_no_longer_needs_carriers() -> None:
    posted = transition(accepted(), LoadStatus.POSTED)
    live = [LoadPosting(load_id=posted.id, board="dat", posting_id="dat-1", rate=Decimal(700))]
    pickup = datetime(2026, 3, 31, 7, tzinfo=EASTERN)
    load = _pickup(posted.model_copy(update={"postings": live}), pickup)
    evening = datetime(2026, 3, 31, 23, 30, tzinfo=EASTERN)
    assert why_take_down(load, evening) is None  # still the pickup day there
    assert not pickup_date_passed(load, evening)
    next_day = evening.astimezone(UTC) + timedelta(hours=1)
    assert why_take_down(load, next_day) == ("its pickup date 03/31 has passed", "expired")
    cancelled = load.model_copy(update={"status": LoadStatus.CANCELLED})
    assert why_take_down(cancelled, evening) == ("the load was cancelled", "removed")
    booked = load.model_copy(update={"status": LoadStatus.BOOKED})
    assert why_take_down(booked, evening) == ("the load is booked", "removed")
    assert why_take_down(load.model_copy(update={"postings": []}), next_day) is None


def test_the_load_board_agent_changes_a_live_posting_instead_of_posting_again() -> None:
    def turns(postings: list[dict[str, object]]) -> list[Turn]:
        return [
            Turn("user", "Post load ld_0123abcd to the load boards."),
            Turn("tool_result", json.dumps({"postings": postings}), name="get_load"),
            Turn("tool_result", json.dumps({"target_buy": 732}), name="get_price"),
        ]

    first = loadboard(turns([]))
    assert isinstance(first, CallTool) and first.name == "post_load"
    live = {"status": "active", "rate": 700}
    action = loadboard(turns([live]))
    assert isinstance(action, CallTool)
    assert (action.name, action.args["rate"]) == ("update_posting", 732.0)
    same = loadboard(turns([{**live, "rate": 732}]))
    assert isinstance(same, Reply) and same.text == "Already posted at 732."
