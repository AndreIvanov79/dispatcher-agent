"""The price check: the same facts always give the same recommendation."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from dispatch.domain import (
    Address,
    Direction,
    EquipmentType,
    Facility,
    LaneHistory,
    Load,
    MarketView,
    Miles,
    PriceRecommendation,
    PricingSettings,
    Stop,
    StopType,
)
from dispatch.domain.pricing import history_of, recommend, same_lane
from dispatch.pricing import place

SETTINGS = PricingSettings()  # target 15 %, minimum 8 %, max 10 % over the target
MARKET = MarketView(provider="mock", low=Decimal(659), avg=Decimal(732), high=Decimal(820))
MILES = Miles(miles=305, source="osrm")
NONE = LaneHistory(days=90)


def check(
    sell: str | None,
    *,
    market: MarketView | None = MARKET,
    miles: Miles | None = MILES,
    history: LaneHistory = NONE,
    missing: str | None = None,
) -> PriceRecommendation:
    return recommend(
        sell_rate=Decimal(sell) if sell else None,
        market=market,
        miles=miles,
        history=history,
        settings=SETTINGS,
        missing=missing,
    )


def test_a_healthy_margin_is_accepted() -> None:
    price = check("1000")
    assert price.decision == "accept"
    assert price.expected_cost == 732
    assert price.target_buy == 732  # the market: below what keeps the target margin
    assert price.max_buy == 805  # target + 10 %, under 1000 − 8 %
    assert (price.margin, price.margin_pct) == (268, Decimal("26.8"))
    assert price.per_mile(price.sell_rate) == Decimal("3.28")
    assert price.reasons == ["margin 26.8% at the expected carrier cost $732, target 15%"]


def test_a_thin_margin_needs_a_look() -> None:
    price = check("800")  # 68 / 800 = 8.5 %: under the target, the market low still pays
    assert price.decision == "review"
    assert price.target_buy == 680  # what keeps 15 %: below the market average
    assert price.max_buy == 736  # 680 + 10 % = 748, capped at 800 − 8 %
    assert "under the target 15%" in price.reasons[0]


def test_a_tender_below_the_market_low_is_declined() -> None:
    price = check("700")  # even a carrier at $659 leaves 5.9 %
    assert price.decision == "decline"
    assert price.reasons[0] == (
        "even at the lowest carrier cost $659 the margin is 5.9%, under the minimum 8%"
    )


def test_our_own_bookings_weigh_in_once_there_are_enough() -> None:
    few = history_of([Decimal(650), Decimal(700)], 90)
    assert check("1000", history=few).expected_cost == 732
    enough = history_of([Decimal(650), Decimal(700), Decimal(720)], 90)
    assert (enough.loads, enough.median, enough.low, enough.high) == (3, 700, 650, 720)
    price = check("1000", history=enough)
    assert price.expected_cost == 716  # (732 + 700) / 2
    assert "our median $700 over 3 loads in 90 days" in price.reasons[1]


def test_without_a_market_rate_our_history_is_used() -> None:
    own = history_of([Decimal(650), Decimal(700), Decimal(720)], 90)
    price = check("1000", market=None, history=own)
    assert (price.decision, price.expected_cost) == ("accept", 700)
    nothing = check("1000", market=None)
    assert nothing.decision == "review"
    assert nothing.reasons == ["no market rate and no loads of our own on this lane"]
    assert nothing.target_buy is None


def test_missing_facts_ask_for_a_person() -> None:
    no_rate = check(None)
    assert no_rate.decision == "review"
    assert no_rate.reasons[0] == "the tender names no rate"
    assert no_rate.target_buy == 732 and no_rate.max_buy == 805
    assert no_rate.margin is None
    unpriced = check("1000", market=None, miles=None, missing="the load has no origin")
    assert unpriced.decision == "review"
    assert unpriced.reasons == ["the load has no origin"]


def test_estimated_miles_are_called_out() -> None:
    price = check("1000", miles=Miles(miles=310, source="osrm", estimated=True))
    assert price.decision == "accept"
    assert price.reasons[-1] == ("310 miles is a straight-line estimate: routing was down")


def test_the_minimum_margin_cannot_exceed_the_target() -> None:
    with pytest.raises(ValidationError, match="min_margin_pct is above target_margin_pct"):
        PricingSettings(target_margin_pct=Decimal(5), min_margin_pct=Decimal(8))


def _load(origin: str, destination: str, equipment: EquipmentType = EquipmentType.VAN) -> Load:
    def stop(seq: int, kind: StopType, where: str) -> Stop:
        city, state = where.split(", ")
        address = Address(city=city, state=state, postal_code="02780")
        return Stop(seq=seq, type=kind, facility=Facility(address=address))

    return Load(
        tenant_id="t",
        direction=Direction.BROKERED,
        equipment=equipment,
        stops=[stop(1, StopType.PICKUP, origin), stop(2, StopType.DELIVERY, destination)],
    )


def test_the_same_lane_means_the_same_states_and_equipment() -> None:
    load = _load("Baldwinsville, NY", "Taunton, MA")
    assert same_lane(_load("Syracuse, NY", "Boston, MA"), load)
    assert not same_lane(_load("Syracuse, NY", "Boston, MA", EquipmentType.REEFER), load)
    assert not same_lane(_load("Boston, MA", "Syracuse, NY"), load)
    assert place(load.stops[1]) == "Taunton, MA 02780"
