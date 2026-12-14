"""The dispatch agent (`truck_dispatch.mode: agent`): what it sees, how the rules judge
its list and what the card makes of it."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dispatch.availability import MemoryAvailabilities
from dispatch.registry import build_providers
from dispatch.tools import Tool
from dispatch.tools.base import ToolError
from dispatch.tools.catalog import build_tools
from dispatch.truck_dispatch import Shortlist, agent_shortlist, agent_view, judge_picks
from tests.conftest import FLEET, make_config
from tests.unit.test_truck_dispatch import shortlist


def mid(external_id: str) -> str:
    return f"mockboard:{external_id}"


def picks(*ids: str) -> list[dict[str, Any]]:
    return [{"match_id": mid(i) if i.startswith("SB-") else i, "why": "…"} for i in ids]


async def test_the_agent_sees_every_load_with_facts_but_no_points_order_or_verdict() -> None:
    found = await shortlist()
    view = agent_view(found, 5)
    assert (view["truck"], view["free_in"], view["pick_up_to"]) == ("101", "Savannah, GA", 5)
    assert view["limits"] == {
        "equipment": "V", "trailer_ft": 53, "max_weight_lbs": 45000, "avoid_states": [],
        "max_deadhead_miles": 150, "min_rpm": 2.0, "pickup_by_local": "18:00 on the pickup day",
        "deliver_by_local": "23:59 on the delivery day", "drive_left_hours": 11.0,
        "free_from_local": "12/14 08:00",
    }  # fmt: skip
    ids = [load["match_id"] for load in view["loads"]]
    assert len(ids) == found.searched == 11 and ids == sorted(ids)  # by id: no ranking
    shown = json.dumps(view)
    for hidden in ("score", "reasons", "reason", "bid", "broker_check", "picks", "excluded"):
        assert f'"{hidden}"' not in shown
    by_id = {load["match_id"]: load for load in view["loads"]}
    assert by_id[mid("SB-1001")] == {
        "match_id": mid("SB-1001"), "lane": "Savannah, GA → Dallas, TX",
        "pickup_date": "2026-12-14", "delivery_date": "2026-12-16", "equipment": "V",
        "length_ft": 53, "weight_lbs": 38000, "posted_rate": 2900.0,
        "broker": "Quillstone Logistics", "broker_mc": "614402", "delivers_to_state": "TX",
        "deadhead_miles": 0, "loaded_miles": 1010, "miles_estimated": False,
        "at_pickup_local": "12/14 08:00", "makes_pickup": True,
        "delivered_local": "12/15 13:12", "makes_delivery": True,
        "broker_authority": "authority active", "pays": 2900.0, "rpm": 2.871,
        "all_in_rpm": 2.871, "market_rpm": 2.4, "market_pct": 0.196, "reloads": 1,
    }  # fmt: skip
    # a load set aside shows the facts that were worked out, not the reason
    los_angeles = by_id[mid("SB-2005")]
    assert los_angeles["makes_delivery"] is False and "pays" not in los_angeles
    assert by_id[mid("SB-2002")]["broker_authority"] == "authority not active"


async def test_the_rules_judge_the_agents_list() -> None:
    found = await shortlist()  # the rules: SB-1001, SB-1002, SB-1003, SB-1005, SB-1004
    rules = [{"match_id": i} for i in found.rules_order]
    assert judge_picks(found, rules).right  # the rules' own list is right

    third = judge_picks(found, picks("SB-1003", "SB-1001"))
    assert third.right and third.got == f"{mid('SB-1003')}, {mid('SB-1001')}"
    assert third.expected == (
        f"first pick one of {mid('SB-1001')}, {mid('SB-1002')}, {mid('SB-1003')}"
    )
    fourth = judge_picks(found, picks("SB-1005", "SB-1001"))
    assert (fourth.verdict, fourth.why) == ("not_top", f"{mid('SB-1005')} is #4 by the rules")
    below = judge_picks(found, picks("SB-1006"))  # breaks no rule, below the list
    assert (below.verdict, below.why) == ("not_top", f"{mid('SB-1006')} is #6 by the rules")
    broken = judge_picks(found, picks("SB-1001", "SB-2005"))
    assert broken.verdict == "excluded"
    assert broken.why == f"{mid('SB-2005')} cannot deliver by 12/15 (there 12/17 22:00)"
    unknown = judge_picks(found, picks("SB-1001", "mockboard:SB-9999"))
    assert (unknown.verdict, unknown.why) == ("unknown", "not on the boards: mockboard:SB-9999")
    assert judge_picks(found, []).verdict == "missed"
    assert judge_picks(found, None).verdict == "missed"  # never proposed

    reefer = await shortlist("102")  # nothing on the board: nothing is right
    assert judge_picks(reefer, []).right and judge_picks(reefer, None).right
    assert judge_picks(reefer, []).expected == "nothing: every load breaks a rule"


async def test_the_card_takes_the_agents_order_without_what_breaks_a_rule() -> None:
    found = await shortlist()
    chosen = [
        {"match_id": mid("SB-1006"), "why": "short hop, a reload at Orlando"},
        {"match_id": mid("SB-2005"), "why": "pays the most"},
        {"match_id": "mockboard:SB-9999", "why": "?"},
        {"match_id": mid("SB-1001"), "why": " "},
        {"match_id": mid("SB-1006"), "why": "again"},
    ]
    card = agent_shortlist(found, chosen, 5)
    assert card.by == "agent" and card.rules_order == found.rules_order
    assert [c.match_id for c in card.picks] == [mid("SB-1006"), mid("SB-1001")]
    assert [c.why for c in card.picks] == ["short hop, a reload at Orlando", None]
    orlando = found.candidate(mid("SB-1006"))
    assert orlando is not None and card.picks[0].bid == orlando.bid  # the code's bid
    assert card.notes == [
        "hours of service unknown: a full day assumed",  # the rules' notes stay
        "the agent's pick Savannah, GA → Los Angeles, CA: cannot deliver by 12/15 "
        "(there 12/17 22:00), left out",
        "the agent's pick mockboard:SB-9999: not on the boards, left out",
    ]
    assert mid("SB-1002") in [c.match_id for c in card.others]
    assert [c.match_id for c in agent_shortlist(found, chosen, 1).picks] == [mid("SB-1006")]

    nothing = agent_shortlist(found, picks("SB-2005"), 5)  # nothing it can bid on
    assert nothing.by == "rules" and nothing.picks == found.picks
    assert nothing.notes[-1] == "the agent picked no load to bid on: the rules' list"


def agent_tools(found: Shortlist | None, *, kept: bool = True) -> dict[str, Tool]:
    config = make_config(fleet=FLEET)
    store = MemoryAvailabilities()
    if found is not None:
        store.set_availability_extra("test", found.availability_id,
                                     {"shortlist": found.model_dump(mode="json")})  # fmt: skip
    names = ["list_candidates", "propose_shortlist"]
    built = build_tools(build_providers(config), config, names,
                        availabilities=store if kept else None)  # fmt: skip
    return {t.name: t for t in built}


async def test_the_agents_tools_show_the_loads_and_take_its_list() -> None:
    found = await shortlist()
    av = found.availability_id
    tools = agent_tools(found)
    view = json.loads(await tools["list_candidates"].run({"availability_id": av}))
    assert view == json.loads(json.dumps(agent_view(found, 5)))
    propose = tools["propose_shortlist"]
    two = {"availability_id": av, "picks": picks("SB-1002", "SB-1001")}
    assert await propose.run(two) == (
        f"Proposed for the card: #1 {mid('SB-1002')}, #2 {mid('SB-1001')}."
    )
    none = {"availability_id": av, "picks": []}
    assert await propose.run(none) == "Proposed: no load for this truck."

    wrong = {
        "no load mockboard:SB-9999 for av_": picks("mockboard:SB-9999"),
        "a load is picked twice": picks("SB-1001", "SB-1001"),
        "at most 5 picks, got 6": picks(*(f"SB-100{n}" for n in range(1, 7))),
        "picks.0.why: Field required": [{"match_id": mid("SB-1001")}],
    }
    for error, chosen in wrong.items():
        with pytest.raises(ToolError, match=error):
            await propose.run({"availability_id": av, "picks": chosen})
    with pytest.raises(ToolError, match="no loads were looked up for av_none"):
        await tools["list_candidates"].run({"availability_id": "av_none"})
    with pytest.raises(ToolError, match="trucks marked free are not kept here"):
        await agent_tools(None, kept=False)["list_candidates"].run({"availability_id": av})

    schema = propose.input_schema()  # nested models written out: no $ref for the API
    assert "$defs" not in schema and "$ref" not in json.dumps(schema)
    assert schema["properties"]["picks"]["items"]["required"] == ["match_id", "why"]
