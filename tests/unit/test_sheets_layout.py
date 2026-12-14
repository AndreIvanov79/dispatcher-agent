from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from dispatch.adapters.storage.sheets_layout import PRESETS, SYSTEM_COLUMNS, layout_from, to_12h
from dispatch.domain import (
    Address,
    BookedCarrier,
    Direction,
    EquipmentType,
    Facility,
    Load,
    LoadRefs,
    Rates,
    Stop,
    StopType,
    TimeWindow,
    TruckAssignment,
)


def full_load() -> Load:
    return Load(
        tenant_id="t",
        direction=Direction.BROKERED,
        customer_name="Acme",
        refs=LoadRefs(shipment_id="S-100"),
        equipment=EquipmentType.REEFER,
        commodity="Produce",
        weight_lbs=42000,
        rates=Rates(linehaul=Decimal("2500")),
        response_required_by=datetime(2026, 3, 4, 15, 0, tzinfo=UTC),
        assigned_dispatcher="anna",
        stops=[
            Stop(
                seq=1,
                type=StopType.PICKUP,
                facility=Facility(
                    account="ACC1",
                    name="Farm",
                    address=Address(
                        line1="1 Main St", city="boston", state="ma", postal_code="02780"
                    ),
                    phone="555-0100",
                ),
                appointment=TimeWindow(start=datetime(2026, 3, 4, 7, 0, tzinfo=UTC)),
            ),
            Stop(
                seq=2,
                type=StopType.DELIVERY,
                facility=Facility(name="DC", address=Address(city="Newark", state="NJ")),
                appointment=TimeWindow(start=datetime(2026, 3, 5, 13, 30, tzinfo=UTC)),
            ),
        ],
    )


@pytest.mark.parametrize(
    ("hour", "minute", "text"),
    [(7, 0, "7AM"), (13, 30, "1:30PM"), (0, 0, "12AM"), (12, 5, "12:05PM")],
)
def test_12_hour_times(hour: int, minute: int, text: str) -> None:
    assert to_12h(datetime(2026, 1, 1, hour, minute, tzinfo=UTC)) == text


def test_tender_full_columns() -> None:
    load = full_load()
    row = PRESETS["tender_full"].values(load)
    assert row["Shipment ID"] == "S-100"
    assert row["Rate"] == "2500.00"
    assert row["Equipment"] == "REEFER"
    assert row["Response Required By"] == "03/04/2026 15:00:00"
    assert (row["Pickup Date"], row["Pickup Time"]) == ("03/04/2026", "07:00")
    assert (row["Delivery Date"], row["Delivery Time"]) == ("03/05/2026", "13:30")
    assert row["Origin City/State"] == "Boston, MA"
    assert row["Origin ZIP"] == "02780"
    assert (row["Origin Account"], row["Origin Phone"]) == ("ACC1", "555-0100")
    assert (row["Dest Account"], row["Dest ZIP"]) == ("", "")
    assert (row["Status"], row["Dispatcher"]) == ("new", "anna")
    assert (row["load_id"], row["version"]) == (load.id, "0")
    assert Load.model_validate_json(row["data"]) == load


def test_dispatcher_board_columns() -> None:
    row = PRESETS["dispatcher_board"].values(full_load())
    assert row["Origin"] == "Boston, MA 7AM"
    assert row["Destination"] == "Newark, NJ 3/5 1:30PM"
    assert row["Pickup Date"] == "03/04/2026"
    assert (row["Equipment"], row["Weight"]) == ("REEFER", "42000")
    assert row["Drop Off Hours"] == ""


def test_an_empty_load_gives_blank_cells() -> None:
    row = PRESETS["tender_full"].values(Load(tenant_id="t", direction=Direction.BROKERED))
    visible = {k: v for k, v in row.items() if k not in SYSTEM_COLUMNS}
    assert set(visible.values()) == {"", "new"}


def test_the_carrier_column_shows_who_hauls_the_load() -> None:
    layout = layout_from(None, [{"header": "Carrier", "value": "carrier"},
                                {"header": "Truck", "value": "truck"}])  # fmt: skip
    brokered = full_load()
    assert layout.values(brokered)["Carrier"] == ""  # not booked yet
    booked = BookedCarrier(name="Quill Freight", mc_number="123456", dot_number="7654321",
                           rate=Decimal("2100"))  # fmt: skip
    row = layout.values(brokered.model_copy(update={"carrier": booked}))
    assert (row["Carrier"], row["Truck"]) == ("Quill Freight (MC 123456, DOT 7654321)", "")
    ours = brokered.model_copy(update={
        "direction": Direction.CARRIER,
        "carrier": BookedCarrier(name="Pine Road", mc_number="223344", rate=Decimal("1850")),
        "truck": TruckAssignment(truck_id="tr_101", unit_number="101", carrier_mc="223344"),
    })  # fmt: skip
    row = layout.values(ours)
    assert (row["Carrier"], row["Truck"]) == ("Pine Road (MC 223344), truck 101", "101")
    # without a carrier snapshot the truck still shows
    by_phone = ours.model_copy(update={"carrier": None})
    assert layout.values(by_phone)["Carrier"] == "truck 101"


def test_custom_columns() -> None:
    layout = layout_from(None, [{"header": "Ref", "value": "shipment_id"}])
    assert layout.headers == ["Ref", "load_id", "version", "updated_at", "data"]
    assert layout.values(full_load())["Ref"] == "S-100"


@pytest.mark.parametrize(
    ("preset", "columns", "error"),
    [
        ("nope", None, "unknown sheet layout"),
        (None, [{"header": "X", "value": "nope"}], "unknown column values"),
        (None, [{"header": "data", "value": "rate"}], "duplicate column headers"),
    ],
)
def test_bad_layouts(preset: str | None, columns: list[dict[str, str]] | None, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        layout_from(preset, columns)
