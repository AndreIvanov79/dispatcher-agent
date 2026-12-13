"""A shipment that comes again is matched to its load, never stored twice."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from dispatch.domain import (
    Address,
    Direction,
    Facility,
    Load,
    LoadRefs,
    LoadStatus,
    Rates,
    Stop,
    StopType,
    TimeWindow,
)
from dispatch.domain.repeats import can_change, merge_repeat, same_shipment


def stop(seq: int, kind: StopType, city: str, day: int) -> Stop:
    when = TimeWindow(start=datetime(2026, 3, day, 7, 0, tzinfo=UTC))
    address = Address(city=city, state="MA")
    return Stop(seq=seq, type=kind, facility=Facility(address=address), appointment=when)


def load(**update: object) -> Load:
    base = Load(
        tenant_id="t",
        direction=Direction.BROKERED,
        customer_name="Example Brewing Co.",
        refs=LoadRefs(shipment_id="S-100", po_numbers=["PO1"]),
        weight_lbs=40000,
        rates=Rates(linehaul=Decimal("2500"), buy_rate=Decimal("2100")),
        stops=[stop(1, StopType.PICKUP, "Boston", 4), stop(2, StopType.DELIVERY, "Taunton", 5)],
        status=LoadStatus.PRICED,
    )
    return base.model_copy(update=update)


def test_a_shipment_is_matched_by_id_and_customer() -> None:
    assert same_shipment(load(), load(customer_name="EXAMPLE BREWING CO"))
    assert same_shipment(load(), load(customer_name=None))  # the resend names no company
    assert not same_shipment(load(), load(customer_name="Other Freight"))
    assert not same_shipment(load(), load(refs=LoadRefs(shipment_id="S-101")))
    assert not same_shipment(load(status=LoadStatus.CANCELLED), load())
    # a broker's rate confirmation with the same number is not the shipper's tender
    assert not same_shipment(load(), load(direction=Direction.CARRIER))


def test_the_same_tender_again_changes_nothing() -> None:
    repeat = merge_repeat(load(), load(id="ld_other"))
    assert (repeat.changes, repeat.updated) == ([], False)


def test_an_unanswered_load_takes_the_revised_values() -> None:
    stored = load()
    revised = load(
        weight_lbs=42000,
        stops=[stop(1, StopType.PICKUP, "Boston", 6), stop(2, StopType.DELIVERY, "Taunton", 7)],
        refs=LoadRefs(shipment_id="S-100", po_numbers=["PO2"]),
        rates=Rates(linehaul=Decimal("2600")),
        commodity=None,  # missing in the resend: the stored value stays
    )
    repeat = merge_repeat(stored.model_copy(update={"commodity": "Beer"}), revised)
    assert repeat.updated
    assert repeat.changes == [
        "weight 40,000 → 42,000 lbs",
        "pickup Wed 03/04 07:00 → Fri 03/06 07:00",
        "delivery Thu 03/05 07:00 → Sat 03/07 07:00",
        "PO PO2",
        "linehaul $2,500.00 → $2,600.00",
    ]
    merged = repeat.load
    assert merged.id == stored.id and merged.commodity == "Beer"
    assert merged.refs.po_numbers == ["PO1", "PO2"]
    assert merged.rates.buy_rate == Decimal("2100")  # our price stays ours
    assert merged.rates.linehaul == Decimal("2600")


def test_an_answered_load_keeps_what_was_agreed() -> None:
    accepted = load(status=LoadStatus.TENDER_ACCEPTED)
    repeat = merge_repeat(accepted, load(weight_lbs=42000))
    assert repeat.changes == ["weight 40,000 → 42,000 lbs"] and not repeat.updated
    assert repeat.load == accepted


def test_an_answered_load_ignores_what_a_resend_only_adds() -> None:
    # The same tender read once from a PDF template and once from a screenshot: the
    # model names the company, words the notes its own way, takes a ref for a PO.
    posted = load(status=LoadStatus.POSTED, customer_name=None, notes="Managed delivery")
    resend = load(
        customer_name="Example Brewing Co.",
        notes="Stop 2: managed delivery appointments",
        refs=LoadRefs(shipment_id="S-100", po_numbers=["PO1", "030100001"]),
    )
    repeat = merge_repeat(posted, resend)
    assert (repeat.changes, repeat.updated, repeat.load) == ([], False, posted)


def test_notes_never_count_as_a_change() -> None:
    repeat = merge_repeat(load(notes="call ahead"), load(notes="Call ahead, please"))
    assert (repeat.changes, repeat.updated) == ([], False)


def test_a_held_load_counts_as_its_status_before_the_hold() -> None:
    assert can_change(load(status=LoadStatus.ON_HOLD, hold_from=LoadStatus.PARSED))
    assert not can_change(load(status=LoadStatus.ON_HOLD, hold_from=LoadStatus.BOOKED))


def test_a_revised_rate_con_moves_a_booked_truck_load_but_not_its_pay() -> None:
    booked = load(direction=Direction.CARRIER, status=LoadStatus.BOOKED)
    revised = load(
        id="ld_other",
        direction=Direction.CARRIER,
        status=LoadStatus.PARSED,
        rates=Rates(linehaul=Decimal("2600")),
        stops=[stop(1, StopType.PICKUP, "Boston", 6), stop(2, StopType.DELIVERY, "Taunton", 7)],
    )
    repeat = merge_repeat(booked, revised)
    assert repeat.updated and repeat.load.stops == revised.stops  # the driver goes by these
    assert repeat.load.rates == booked.rates and repeat.load.status is LoadStatus.BOOKED
    assert repeat.changes == [
        "pickup Wed 03/04 07:00 → Fri 03/06 07:00",
        "delivery Thu 03/05 07:00 → Sat 03/07 07:00",
        "linehaul $2,500.00 → $2,600.00 (not changed: settle it with the broker)",
    ]
    same_pay = merge_repeat(booked, revised.model_copy(update={"rates": booked.rates}))
    assert "linehaul" not in " ".join(same_pay.changes)
    only_pay = merge_repeat(booked, booked.model_copy(update={"rates": revised.rates}))
    assert (only_pay.updated, len(only_pay.changes)) == (False, 1)
