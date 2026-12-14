"""The driver's instructions: the code's text from the load."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from dispatch.domain import Direction, Load
from dispatch.domain.models import (
    Address,
    BookedCarrier,
    EquipmentType,
    Facility,
    LoadRefs,
    Rates,
    SourceRef,
    Stop,
    StopType,
    TimeWindow,
    TruckAssignment,
)
from dispatch.driver_messages import broker_email, driver_text


def at(day: int, hour: int, minute: int = 0, *, offset: int) -> datetime:
    """As stored: the rate con's clock with its UTC offset (no zone name)."""
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone(timedelta(hours=offset)))


def a_load(**update: object) -> Load:
    pickup = Stop(
        seq=1,
        type=StopType.PICKUP,
        facility=Facility(
            name="Made-up Mill",
            address=Address(
                line1="1 Mill Rd", line2="Dock 4", city="Macon", state="GA", postal_code="31201"
            ),
            phone="(555) 010-0200",
        ),
        appointment=TimeWindow(start=at(14, 8, offset=-5), end=at(14, 10, 30, offset=-5)),
        reference="PU-1",
        notes="Check in at the guard shack",
    )
    delivery = Stop(
        seq=2,
        type=StopType.DELIVERY,
        facility=Facility(address=Address(city="Denver", state="CO")),
        appointment=TimeWindow(start=at(16, 8, offset=-7), end=at(17, 8, offset=-7)),
    )
    load = Load(
        tenant_id="t",
        direction=Direction.CARRIER,
        customer_name="Made-up Brokerage",
        refs=LoadRefs(
            shipment_id="MB-7",
            po_numbers=["PO1", "PO2"],
            trip_number="T9",
            extra={
                "seal": "S-55",
                "board_id": "SB-1",
                "broker_email": "b@x.example",
                "rate_con_of": "ld_1",
            },
        ),
        equipment=EquipmentType.REEFER,
        equipment_length_ft=53,
        weight_lbs=40100,
        stops=[pickup, delivery],
        rates=Rates(linehaul=Decimal("2000"), fuel_surcharge=Decimal("150")),
        notes="Keep at 34F\n\n  No double stacking ",
        truck=TruckAssignment(truck_id="tr_1", unit_number="7"),
    )
    return load.model_copy(update=update)


def test_the_instructions_read_in_the_stops_own_time() -> None:
    assert driver_text(a_load()) == "\n".join(
        [
            "Load MB-7 · truck 7",
            "Broker: Made-up Brokerage",
            "53' Reefer · 40,100 lbs",
            "",
            "1. PICKUP · Mon 12/14 08:00–10:30 EST",
            "Made-up Mill",
            "1 Mill Rd",
            "Dock 4",
            "Macon, GA 31201",
            "Phone: (555) 010-0200",
            "Ref: PU-1",
            "Check in at the guard shack",
            "",
            "2. DELIVERY · Wed 12/16 08:00 – Thu 12/17 08:00 MST",
            "Denver, CO",
            "",
            "PO: PO1, PO2",
            "Trip: T9",
            "Seal: S-55",  # our own notes about the booking are left out
            "Notes:",
            "- Keep at 34F",
            "- No double stacking",
        ]
    )


def test_a_stop_in_another_zone_of_its_state_keeps_its_clock() -> None:
    # El Paso keeps mountain time; Texas is central in the state table
    el_paso = Stop(
        seq=1,
        type=StopType.PICKUP,
        facility=Facility(address=Address(city="El Paso", state="TX")),
        appointment=TimeWindow(start=at(14, 7, offset=-7)),
    )
    assert "1. PICKUP · Mon 12/14 07:00 UTC-07:00" in driver_text(a_load(stops=[el_paso]))


def test_the_rate_only_when_the_tenant_shows_it() -> None:
    assert "Rate" not in driver_text(a_load())
    # booked: what the booking pays; else the rate confirmation's linehaul
    booked = a_load(carrier=BookedCarrier(name="Client LLC", rate=Decimal("2150")))
    assert driver_text(booked, show_rate=True).endswith("\n\nRate: $2,150.00")
    assert driver_text(a_load(), show_rate=True).endswith("\n\nRate: $2,000.00")


def test_the_signed_rate_con_goes_back_to_whoever_sent_it() -> None:
    mail = SourceRef(channel="email", sender="loads@brokerage.example")
    assert broker_email(a_load(source=mail)) == "loads@brokerage.example"
    assert broker_email(a_load()) == "b@x.example"  # booked by phone: the board's contact
    assert broker_email(a_load(refs=LoadRefs())) is None
