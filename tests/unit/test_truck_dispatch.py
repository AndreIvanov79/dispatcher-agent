"""Loads for a free truck: found on the boards, ranked by code, each with its reasons."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest

from dispatch.adapters.mock.eld import MockEld
from dispatch.adapters.mock.loadboard import MockLoadBoard
from dispatch.domain import Availability, EquipmentType
from dispatch.ports.base import NotFoundError, Port, ProviderUnavailableError
from dispatch.ports.loadboard import SearchCriteria
from dispatch.registry import build_providers
from dispatch.testing.boards import seeded_board
from dispatch.truck_dispatch import Shortlist, make_shortlist
from tests.conftest import FLEET, make_config

NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
MORNING = datetime(2026, 12, 14, 13, 0, tzinfo=UTC)  # 08:00 in Savannah


def providers(**extra: Any) -> dict[str, Any]:
    return {
        "loadboard": [seeded_board()],
        "rates": [{"provider": "mock"}],
        "vetting": [{"provider": "mock"}],
        **extra,
    }


async def shortlist(
    unit: str = "101",
    place: str = "Savannah, GA",
    *,
    available_from: datetime = MORNING,
    ports: dict[str, Any] | None = None,
    **settings: Any,
) -> Shortlist:
    config = make_config(fleet=FLEET, providers=ports or providers(), truck_dispatch=settings)
    built = build_providers(config)
    assert built.fleet is not None
    fleet = await built.fleet.fleet()
    item = Availability(tenant_id="test", truck_id=f"tr_{unit}", unit_number=unit,
                        place=place, available_from=available_from)  # fmt: skip
    return await make_shortlist(built, config.truck_dispatch, fleet, item, now=NOW)


def ids(found: Shortlist) -> list[str]:
    return [c.match.external_id for c in found.picks]


def excluded(found: Shortlist) -> dict[str, str]:
    return {e.match_id.split(":")[1]: e.reason for e in found.excluded}


async def test_the_best_loads_come_first_with_their_reasons() -> None:
    found = await shortlist()
    assert found.searched == 11
    assert ids(found) == ["SB-1001", "SB-1002", "SB-1003", "SB-1005", "SB-1004"]
    best = found.picks[0]
    assert (best.deadhead_miles, best.loaded_miles, best.rpm, best.all_in_rpm) == (
        0,
        1010,
        2.871,
        2.871,
    )
    assert (best.market_rpm, best.market_pct, best.reloads, best.bid) == (
        2.4,
        0.196,
        1,
        Decimal(2900),
    )
    assert best.broker_check == "ok"
    assert best.reasons == [
        "$2,900 for 1010 mi: $2.87/mi, all-in $2.87/mi with 0 mi empty",
        "+20% vs market $2.40/mi",
        "1 load out of Dallas, TX on 12/16",
        "at the pickup 12/14 08:00",
        "broker MC 614402: authority active",
        "bid $2,900: the posted rate",
    ]
    assert best.score == pytest.approx(287.1 + 19.6 + 4)
    assert found.pick(1) is best and found.pick(6) is None and found.pick(0) is None
    assert found.candidate("mockboard:SB-1002") is found.picks[1]


async def test_loads_that_break_a_rule_are_set_aside_with_the_reason() -> None:
    assert excluded(await shortlist()) == {
        "SB-2001": "pays $1.50/mi, under the truck's $2.00 minimum",
        "SB-2002": "broker MC 689930: authority not active",
        "SB-2003": "166 mi empty to the pickup, over 150",
        "SB-2004": "47,000 lbs is over 45,000",
        "SB-2005": "cannot deliver by 12/15 (there 12/17 22:00)",
    }


async def test_each_truck_has_its_own_limits() -> None:
    flatbed = await shortlist("201")  # 48 ft, at most 100 mi empty, avoids Florida
    assert ids(flatbed) == ["SB-3002"]
    assert excluded(flatbed) == {
        "SB-3001": "needs 53 ft, the trailer is 48 ft",
        "SB-3003": "delivers to FL, a state the truck avoids",
    }
    pickier = await shortlist(min_rpm=2.6)
    assert ids(pickier) == ["SB-1001", "SB-1002", "SB-1005", "SB-1003"]
    assert "under the truck's $2.60 minimum" in excluded(pickier)["SB-1004"]
    nashville = pickier.picks[2]  # no rate posted: never bid under the truck's minimum
    assert nashville.bid == 1300
    assert nashville.reasons[-1] == (
        "no rate posted: bid $1,300, the truck's minimum (market $1,200)"
    )
    reefer = await shortlist("102")  # no reefer loads on this board
    assert reefer.picks == [] and reefer.searched == 0


async def test_more_reloads_can_lift_a_load() -> None:
    found = await shortlist(reload_points=10, reload_points_max=40)
    assert ids(found)[:2] == ["SB-1002", "SB-1001"]  # three loads out of Atlanta
    assert "3 loads out of Atlanta, GA on 12/15" in found.picks[0].reasons


async def test_the_bid_is_the_posted_rate_raised_toward_market() -> None:
    found = await shortlist(shortlist_size=10)
    by_id = {c.match.external_id: c for c in found.picks}
    assert by_id["SB-1001"].bid == 2900  # posted above market
    assert by_id["SB-1004"].bid == 1200  # market $1,176, rounded up, within +10%
    assert by_id["SB-1006"].bid == 600  # market $624, but at most $616: down to $600
    assert by_id["SB-1006"].reasons[-1] == "bid $600: posted $560, market $624"
    nashville = by_id["SB-1005"]  # no rate posted
    assert (nashville.bid, nashville.rate) == (1200, 1200)
    assert nashville.reasons[-1] == "no rate posted: bid $1,200 at market"
    no_market = await shortlist(ports=providers(rates=[]), shortlist_size=10)
    plain = {c.match.external_id: c for c in no_market.picks}["SB-1005"]
    assert plain.bid == 1100 and plain.market_rpm is None  # $2.00 x 500 + 10%
    assert "no market rate" in plain.reasons


async def test_the_driver_must_make_the_pickup_on_their_hours() -> None:
    tired = providers(eld=[{"provider": "mock", "options": {"hos": {"drv-101": {"drive": 60}}}}])
    found = await shortlist(ports=tired)
    assert "hours of service unknown: a full day assumed" not in found.notes
    # 141 mi to Jacksonville with an hour left: a 10 hour break first, there at 20:49
    assert excluded(found)["SB-1003"] == "cannot reach the pickup on 12/14 (there 12/14 20:49)"
    rested = await shortlist(ports=providers(eld=[{"provider": "mock"}]))
    assert "SB-1003" in ids(rested)
    late = await shortlist(available_from=datetime(2026, 12, 14, 22, 0, tzinfo=UTC))
    assert "cannot reach the pickup on 12/14" in excluded(late)["SB-1003"]


async def test_a_broker_not_checked_is_kept_and_said(monkeypatch: pytest.MonkeyPatch) -> None:
    from dispatch.adapters.mock.vetting import MockVetting

    async def down(self: MockVetting, **_: Any) -> None:
        raise ProviderUnavailableError("FMCSA is down")

    monkeypatch.setattr(MockVetting, "lookup", down)
    found = await shortlist()
    assert {c.broker_check for c in found.picks} == {"unchecked"}
    assert "broker MC 614402 not checked: FMCSA is down" in found.picks[0].reasons
    assert "SB-2002" in ids(await shortlist(shortlist_size=10))


async def test_a_place_not_found_says_so() -> None:
    found = await shortlist(place="Atlantis, GA")
    assert found.picks == [] and found.notes == ["cannot place Atlantis, GA"]


async def test_the_mock_board_makes_up_loads_around_real_cities() -> None:
    board = MockLoadBoard()
    criteria = SearchCriteria(origin_city="Savannah", origin_state="GA", equipment="V",
                              pickup_date=date(2026, 12, 14),
                              pickup_date_to=date(2026, 12, 15))  # fmt: skip
    found = await board.search_loads(criteria)
    assert found and found == await board.search_loads(criteria)  # the same search, same loads
    assert all(m.equipment is EquipmentType.VAN and m.broker_mc for m in found)
    assert all(m.broker_mc and m.broker_mc.isdigit() for m in found)
    assert all(m.contact_email and m.contact_email.endswith(".example") for m in found)
    narrow = criteria.model_copy(update={"max_deadhead_miles": 30, "destination_states": ["TX"]})
    assert {m.origin for m in await board.search_loads(narrow)} <= {"Savannah, GA"}
    assert all(m.destination.endswith("TX") for m in await board.search_loads(narrow))


async def test_a_trial_board_sends_bids_to_an_address_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    criteria = SearchCriteria(origin_city="Savannah", origin_state="GA", equipment="V",
                              pickup_date=date(2026, 12, 14))  # fmt: skip
    monkeypatch.setenv("TRIAL_BROKER", " broker@trial.example ")
    board = MockLoadBoard(broker_email_env="TRIAL_BROKER")
    found = await board.search_loads(criteria)
    assert found and {m.contact_email for m in found} == {"broker@trial.example"}
    assert [m.external_id for m in found] == [
        m.external_id for m in await MockLoadBoard().search_loads(criteria)
    ]
    monkeypatch.setenv("TRIAL_BROKER", "not an address")
    with pytest.raises(ValueError, match=r"TRIAL_BROKER in \.env holds no address") as caught:
        MockLoadBoard(broker_email_env="TRIAL_BROKER")
    assert "not an address" not in str(caught.value)
    monkeypatch.delenv("TRIAL_BROKER")
    with pytest.raises(ValueError, match="holds no address"):
        MockLoadBoard(broker_email_env="TRIAL_BROKER")


async def test_the_mock_eld_knows_the_vehicles_it_is_given() -> None:
    eld = MockEld(vehicles={"veh-101": "Savannah, GA"}, hos={"drv-1": {"drive": 90}})
    where = await eld.get_location("veh-101")
    assert where.description == "Savannah, GA" and round(where.lat) == 32
    with pytest.raises(NotFoundError):
        await eld.get_location("veh-999")
    assert (await eld.get_hos("drv-1")).drive_remaining_min == 90
    assert (await eld.get_hos("drv-2")).drive_remaining_min == 11 * 60


def test_the_seeded_board_is_a_provider_entry() -> None:
    built = build_providers(make_config(providers=providers()))
    (board,) = built.all(Port.LOADBOARD)
    assert board.seeded and board.seeded[0].board == "mockboard"
