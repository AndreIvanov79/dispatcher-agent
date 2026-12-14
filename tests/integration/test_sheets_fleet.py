"""The fleet as the "Fleet" tab of Google Sheets (DISPATCH_FLEET_SOURCE=storage): a row per
truck with its client and driver, which people type and edit. The contract (the same
snapshot as the config, changes kept, a unit or an MC once) is in
tests/contract/test_fleet_source.py; here: what people do to the tab."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from dispatch.adapters.storage.gsheets import GoogleSheetsLoadRepository
from dispatch.adapters.storage.sheets_fleet import HEADERS
from dispatch.domain import Address, Carrier, Driver, Truck
from dispatch.domain.models import EquipmentType
from dispatch.fleet import fleet_lines, import_fleet
from tests.conftest import FLEET, make_config
from tests.sheets_fake import FakeWorksheet

TENANT = "t1"
TYPED = ["Unit", "Equipment", "Home", "Min RPM", "Avoid states", "Client", "MC", "Driver",
         "Driver Telegram id", "Notes"]  # fmt: skip


def fleet_repo(tab: FakeWorksheet, tenant: str = TENANT) -> GoogleSheetsLoadRepository:
    return GoogleSheetsLoadRepository(
        tenant_id=tenant, sheet=FakeWorksheet(), fleet_sheet=tab, retry_delays=()
    )


def cell(tab: FakeWorksheet, row: int, header: str) -> str:
    rows = tab.get_all_values()
    return rows[row - 1][rows[0].index(header)]


async def test_rows_typed_by_hand_read_as_the_fleet() -> None:
    tab = FakeWorksheet([
        TYPED,
        ["105", "van", "savannah ga", "$2.75", "fl; ga", "Pine Road", "MC 223344", "Mike",
         "4001", "new tires"],
        ["#106", "REEFER", "", "", "", "", "MC-556677", "", "", ""],
        ["", "", "", "", "", "Delta Owner Ops", "334455", "", "", "no trucks yet"],
    ])  # fmt: skip
    fleet = await fleet_repo(tab).fleet()
    assert fleet.problems == []
    van = fleet.truck("105")
    assert van == Truck(
        id="tr_105", tenant_id=TENANT, unit_number="105", equipment=EquipmentType.VAN,
        home_base=Address(city="Savannah", state="GA"), min_rpm=2.75, avoid_states=["FL", "GA"],
        carrier_id="cr_mc223344", driver_id="dr_105",
    )  # fmt: skip
    assert fleet.driver_of(van) == Driver(
        id="dr_105", tenant_id=TENANT, name="Mike", telegram_chat_id="4001"
    )
    reefer = fleet.truck("106")
    assert reefer is not None and reefer.id == "tr_106" and reefer.driver_id is None
    no_name = fleet.carrier_of(reefer)
    assert no_name is not None and (no_name.id, no_name.name) == ("cr_mc556677", "MC 556677")
    assert [c.name for c in fleet.carriers] == ["Pine Road", "Delta Owner Ops", "MC 556677"]
    assert tab.calls == [("get_all_values", {})]  # reading writes nothing


async def test_a_row_that_does_not_read_is_left_out_and_named() -> None:
    tab = FakeWorksheet([
        TYPED,
        ["101", "Box truck", "", "", "", "", "", "", "", ""],
        ["102", "Reefer", "", "", "", "", "", "Lena", "@lena", ""],
        ["103", "Flatbed", "Atlantis", "", "", "", "", "", "", ""],
        ["104", "V", "", "cheap", "", "", "", "", "", ""],
        ["105", "V", "", "", "", "", "", "", "", ""],
        ["#105", "R", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "5001", ""],
        ["107", "Step deck", "", "", "", "", "", "", "", ""],
    ])  # fmt: skip
    repo = fleet_repo(tab)
    fleet = await repo.fleet()
    assert [t.unit_number for t in fleet.trucks] == ["105", "107"]
    known = "Dry van, Reefer, Flatbed, Step deck, Power only, Other equipment"
    assert fleet.problems == [
        f"Fleet tab, row 2, Equipment: 'Box truck' is not one of {known}; the row is left out",
        "Fleet tab, row 3, Driver Telegram id: digits only (the driver's /start shows it); "
        "the row is left out",
        """Fleet tab, row 4, Home: 'Atlantis': "City, ST" expected; the row is left out""",
        "Fleet tab, row 5, Min RPM: 'cheap' is not a number; the row is left out",
        "Fleet tab, row 8, Driver: a name is needed; the row is left out",
        "Fleet tab, row 7: unit 105 is on row 6 too; row 6 counts",
    ]
    assert not any("@lena" in p or "5001" in p for p in fleet.problems)  # Telegram ids
    assert fleet_lines(fleet)[-1].startswith("⚠️ Fleet tab, row 7: unit 105")


async def test_saving_keeps_peoples_columns_and_order() -> None:
    tab = FakeWorksheet([
        ["Notes", "Driver", "Unit", "Equipment"],
        ["owner drives", "Omar", "201", "Flatbed"],
    ])  # fmt: skip
    repo = fleet_repo(tab)
    (flatbed,) = (await repo.fleet()).trucks
    await repo.save_fleet_record(flatbed.model_copy(update={"min_rpm": 3.1}))
    rows = tab.get_all_values()
    assert rows[0][:4] == ["Notes", "Driver", "Unit", "Equipment"]
    assert rows[0][4:] == [h for h in HEADERS if h not in rows[0][:4]]  # added at the end
    assert rows[1][:4] == ["owner drives", "Omar", "201", "Flatbed"]
    assert (cell(tab, 2, "Min RPM"), cell(tab, 2, "truck_id")) == ("3.1", "tr_201")
    assert (cell(tab, 2, "driver_id"), cell(tab, 2, "tenant_id")) == ("dr_201", TENANT)
    assert cell(tab, 2, "updated_at")
    after = await repo.fleet()
    assert after.truck("201") == flatbed.model_copy(update={"min_rpm": 3.1})
    assert [d.name for d in after.drivers] == ["Omar"]


async def test_a_client_repeats_on_each_of_its_trucks() -> None:
    tab = FakeWorksheet()
    repo = fleet_repo(tab)
    await import_fleet(make_config(tenant_id=TENANT, fleet=FLEET), repo)
    rows = tab.get_all_values()
    assert [r[0] for r in rows] == ["Unit", "101", "102", "201"]  # the config's order
    fleet = await repo.fleet()
    pine = next(c for c in fleet.carriers if c.mc_number == "223344")
    await repo.save_fleet_record(pine.model_copy(update={"phone": "555-0100"}))
    assert [cell(tab, n, "Client phone") for n in (2, 3, 4)] == ["555-0100", "555-0100", ""]
    # a client without trucks has a row of its own, gone once a truck of theirs is saved
    new = Carrier(id="cr_mc778899", tenant_id=TENANT, name="Gulf Haulers", mc_number="778899")
    await repo.save_fleet_record(new)
    assert cell(tab, 5, "Client") == "Gulf Haulers" and cell(tab, 5, "Unit") == ""
    truck = Truck(tenant_id=TENANT, unit_number="301", equipment=EquipmentType.REEFER,
                  carrier_id=new.id)  # fmt: skip
    await repo.save_fleet_record(truck)
    rows = tab.get_all_values()
    # the client's own row was cleared, and the new truck's row went in its place
    assert [(r[0], r[rows[0].index("Client")]) for r in rows[4:]] == [("301", "Gulf Haulers")]
    assert len((await repo.fleet()).carriers) == 3


async def test_a_driver_taken_off_a_truck_stays_in_the_fleet() -> None:
    tab = FakeWorksheet()
    repo = fleet_repo(tab)
    await import_fleet(make_config(tenant_id=TENANT, fleet=FLEET), repo)
    fleet = await repo.fleet()
    reefer = fleet.truck("102")
    assert reefer is not None
    await repo.save_fleet_record(reefer.model_copy(update={"driver_id": None}))
    after = await repo.fleet()
    assert [d.name for d in after.drivers] == ["Mike", "Lena", "Omar"]  # dr_101, dr_102…
    assert cell(tab, 3, "Driver") == "" and cell(tab, 5, "Driver") == "Lena"
    # she drives 201 now: her own row goes, Omar keeps a row of his
    flatbed = after.truck("201")
    assert flatbed is not None
    await repo.save_fleet_record(flatbed.model_copy(update={"driver_id": "dr_102"}))
    rows = tab.get_all_values()
    drivers = [(r[0], r[rows[0].index("Driver")]) for r in rows[1:]]
    assert drivers == [("101", "Mike"), ("102", ""), ("201", "Lena"), ("", "Omar")]


async def test_removing_a_client_keeps_their_trucks_pointing_at_them() -> None:
    tab = FakeWorksheet()
    repo = fleet_repo(tab)
    config = make_config(tenant_id=TENANT, fleet=FLEET)
    await import_fleet(config, repo)
    assert await repo.remove_fleet_record("carrier", "cr_mc223344") is True
    assert await repo.remove_fleet_record("carrier", "cr_mc223344") is False
    fleet = await repo.fleet()
    truck = fleet.truck("101")
    assert truck is not None and truck.carrier_id == "cr_mc223344"
    assert fleet.carrier_of(truck) is None and cell(tab, 2, "Client") == ""
    await import_fleet(config, repo)  # saved again: the cells come back
    assert [cell(tab, n, "Client") for n in (2, 3)] == ["Pine Road Trucking LLC"] * 2
    assert await repo.remove_fleet_record("truck", "tr_201") is True
    rows = tab.get_all_values()
    assert rows[3][0] == "" and rows[3][rows[0].index("Driver")] == "Omar"
    assert len((await repo.fleet()).drivers) == 3


async def test_the_tab_is_made_on_the_first_save(monkeypatch: pytest.MonkeyPatch) -> None:
    import gspread

    loads, made = FakeWorksheet(), FakeWorksheet()
    added: list[dict[str, Any]] = []

    def worksheet(title: str) -> FakeWorksheet:
        if title == "Fleet" and added:
            return made
        raise gspread.exceptions.WorksheetNotFound(title)

    def add_worksheet(**options: Any) -> FakeWorksheet:
        added.append(options)
        return made

    book = SimpleNamespace(worksheet=worksheet, add_worksheet=add_worksheet, sheet1=loads)
    monkeypatch.setenv("DISPATCH_TEST_CREDS", "/nonexistent/key.json")
    monkeypatch.setattr(
        gspread, "service_account", lambda **_: SimpleNamespace(open_by_key=lambda _: book)
    )
    repo = GoogleSheetsLoadRepository("sheet-id", tenant_id=TENANT,
                                      credentials_env="DISPATCH_TEST_CREDS")  # fmt: skip
    assert (await repo.fleet()).trucks == [] and added == []  # reading makes no tab
    await repo.save_fleet_record(
        Truck(tenant_id=TENANT, unit_number="9", equipment=EquipmentType.VAN)
    )
    assert added == [{"title": "Fleet", "rows": 100, "cols": 26}]
    assert [t.unit_number for t in (await repo.fleet()).trucks] == ["9"]
    with pytest.raises(ValueError, match="tabs of their own"):
        GoogleSheetsLoadRepository("sheet-id", tenant_id=TENANT, worksheet="Fleet")


async def test_another_tenants_rows_are_not_touched() -> None:
    tab = FakeWorksheet()
    await import_fleet(make_config(tenant_id="t2", fleet=FLEET), fleet_repo(tab, "t2"))
    theirs = tab.get_all_values()
    repo = fleet_repo(tab)
    assert (await repo.fleet()).trucks == []
    await import_fleet(make_config(tenant_id=TENANT, fleet=FLEET), repo)
    rows = tab.get_all_values()
    assert rows[: len(theirs)] == theirs and len(rows) == 2 * len(theirs) - 1
    assert len((await fleet_repo(tab, "t2").fleet()).trucks) == 3
    assert {cell(tab, n, "tenant_id") for n in range(5, 8)} == {TENANT}
    with pytest.raises(ValueError, match="belongs to tenant"):
        await repo.save_fleet_record(Driver(tenant_id="t2", name="Stranger"))
