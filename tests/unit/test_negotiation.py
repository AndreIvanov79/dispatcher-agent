"""The next step with a load's offers: decided by code, the same in both modes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from dispatch.domain import (
    BookedCarrier,
    Direction,
    Load,
    LoadRefs,
    Offer,
    VettingReport,
    VettingVerdict,
)
from dispatch.domain.pricing import LaneHistory, PriceRecommendation
from dispatch.negotiation import countered, next_step

T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)


def priced(target: str = "732", ceiling: str = "805") -> Load:
    price = PriceRecommendation(decision="accept", history=LaneHistory(days=90),
                                target_buy=Decimal(target), max_buy=Decimal(ceiling))  # fmt: skip
    return Load(tenant_id="t", direction=Direction.BROKERED, refs=LoadRefs(shipment_id="S1"),
                pricing=price)  # fmt: skip


def offer(amount: str, mc: str = "123456", verdict: str | None = "pass", *, minutes: int = 0,
          email: str | None = "joe@carrier.example", **fields: object) -> Offer:  # fmt: skip
    vetting = VettingReport(verdict=VettingVerdict(verdict), provider="mock") if verdict else None
    return Offer(load_id="ld", party_name="Joe", mc_number=mc, amount=Decimal(amount),
                 channel="email", contact_email=email, vetting=vetting,
                 received_at=T0 + timedelta(minutes=minutes), **fields)  # type: ignore[arg-type]  # fmt: skip


def with_offers(*offers: Offer, load: Load | None = None) -> Load:
    return (load or priced()).model_copy(update={"offers": list(offers)})


@pytest.mark.parametrize(
    ("amount", "action", "counter"),
    [
        ("700", "book_carrier", None),  # at or below the target: book
        ("732", "book_carrier", None),
        ("780", "counter_offer", Decimal(732)),  # up to the max buy: counter at the target
        ("805", "counter_offer", Decimal(732)),
        ("900", "counter_offer", Decimal(805)),  # above the max buy: counter at the max buy
    ],
)
def test_the_first_offer_of_a_carrier(amount: str, action: str, counter: Decimal | None) -> None:
    good = offer(amount)
    step = next_step(with_offers(good))
    assert (step.action, step.offer) == (action, good)
    assert step.amount == (counter if counter is not None else Decimal(amount))
    args = step.tool_args("ld")
    assert args is not None and args["offer_id"] == good.id
    assert ("amount" in args) == (action == "counter_offer")


@pytest.mark.parametrize(("answer", "action"), [("805", "book_carrier"), ("850", "wait")])
def test_after_one_counter_the_answer_is_booked_or_waited_on(answer: str, action: str) -> None:
    first = offer("900", countered=Decimal(805), countered_at=T0 + timedelta(minutes=1))
    reply = offer(answer, minutes=5)
    step = next_step(with_offers(first, reply))
    assert step.action == action and countered(with_offers(first, reply), reply) == 805
    assert "countered once at $805.00" in step.why


def test_without_an_email_a_carrier_is_booked_within_the_max_or_waited_on() -> None:
    assert next_step(with_offers(offer("780", email=None))).action == "book_carrier"
    step = next_step(with_offers(offer("900", email=None)))
    assert step.action == "wait" and "no email to counter by" in step.why


def test_only_passed_carriers_are_taken_the_cheapest_first() -> None:
    cheap_fail, cheap_warn = offer("500", "123450", "fail"), offer("600", "123451", "warn")
    unvetted, passed, cheaper = offer("650", "123452", None), offer("720"), offer("710", "999999")
    step = next_step(with_offers(cheap_fail, cheap_warn, unvetted, passed, cheaper))
    assert (step.action, step.offer) == ("book_carrier", cheaper)
    assert next_step(with_offers(cheap_fail, cheap_warn)).action == "wait"


def test_counters_are_whole_dollars_never_above_the_price_check() -> None:
    load = with_offers(offer("900"), load=priced("732.60", "805.90"))
    assert next_step(load).amount == Decimal(805)
    load = with_offers(offer("780"), load=priced("732.60", "805.90"))
    assert next_step(load).amount == Decimal(732)


def test_no_price_check_or_a_booked_load() -> None:
    bare = Load(tenant_id="t", direction=Direction.BROKERED, refs=LoadRefs(shipment_id="S1"),
                offers=[offer("700")])  # fmt: skip
    assert next_step(bare).action == "wait"
    carrier = BookedCarrier(offer_id="of_1", name="Swift", rate=Decimal(700))
    booked = with_offers(offer("700")).model_copy(update={"carrier": carrier})
    step = next_step(booked)
    assert step.action == "booked" and step.tool_args("ld") is None


def test_the_step_in_words() -> None:
    step = next_step(with_offers(offer("900")))
    assert step.describe() == "counter Joe (MC 123456) at $805.00"
    assert step.as_dict("ld")["tool_args"] == {
        "load_id": "ld", "offer_id": step.offer.id, "amount": 805.0,  # type: ignore[union-attr]
    }  # fmt: skip
