"""Contract every fleet source must pass (DISPATCH_FLEET_SOURCE).

`config` (trucks in the tenant YAML, people from .env) and `storage` (the main database:
memory, SQLite, Postgres, the Fleet tab of Google Sheets; filled by `dispatch-spike fleet
import`) must give the worker and the flows the same snapshot. The storage also keeps
changes, and refuses a unit or an MC number twice.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete

from dispatch.adapters.storage.sql import fleet as fleet_table
from dispatch.config import ProviderConfig
from dispatch.domain import Carrier, Driver, Truck
from dispatch.domain.models import EquipmentType
from dispatch.fleet import ConfigFleet, fleet_store, import_fleet
from dispatch.ports.base import ConflictError, Port
from dispatch.ports.fleet import Fleet, FleetSource, FleetStore
from dispatch.registry import create_adapter
from tests.conftest import DRIVER_MIKE, FLEET, make_config
from tests.sheets_fake import FakeWorksheet

TENANT, OTHER = "fleet-contract", "fleet-contract-other"
POSTGRES_URL = os.environ.get("DISPATCH_TEST_POSTGRES_URL")
POSTGRES = pytest.param(
    "postgres",
    marks=[
        pytest.mark.postgres,
        pytest.mark.skipif(not POSTGRES_URL, reason="DISPATCH_TEST_POSTGRES_URL not set"),
    ],
)
CONFIG = make_config(tenant_id=TENANT, fleet=FLEET)
SHEETS: dict[Path, tuple[FakeWorksheet, FakeWorksheet]] = {}  # a test's spreadsheet: two tabs


def open_store(kind: str, tmp_path: Path, tenant: str = TENANT) -> FleetStore:
    options: dict[str, Any] = {}
    if kind == "sqlite":
        options = {"path": str(tmp_path / "loads.sqlite")}
    elif kind == "postgres":
        options = {"url": POSTGRES_URL}
    elif kind == "gsheets":
        loads, fleet = SHEETS.setdefault(tmp_path, (FakeWorksheet(), FakeWorksheet()))
        options = {"sheet": loads, "fleet_sheet": fleet, "retry_delays": ()}
    repo = create_adapter(
        Port.STORAGE, ProviderConfig(provider=kind, options=options), tenant_id=tenant
    )
    store = fleet_store(repo)
    assert store is not None, f"{kind} keeps no fleet"
    return store


@pytest.fixture(params=["config", "memory", "sqlite", "gsheets", POSTGRES])
async def source(request: pytest.FixtureRequest, tmp_path: Path) -> FleetSource:
    if request.param == "config":
        return ConfigFleet(CONFIG)
    store = open_store(request.param, tmp_path)
    if request.param == "postgres":  # a shared database: start from empty tenants
        with store.engine.begin() as conn:  # type: ignore[attr-defined]
            conn.execute(delete(fleet_table).where(fleet_table.c.tenant_id.in_([TENANT, OTHER])))
    await import_fleet(CONFIG, store)
    return store


@pytest.fixture
async def store(source: FleetSource) -> FleetStore:
    """Only the storage sources (they keep changes)."""
    if isinstance(source, ConfigFleet):
        pytest.skip("the config fleet is read-only")
    return source  # type: ignore[return-value]


def by_id(fleet: Fleet) -> tuple[list[Carrier], list[Truck], list[Driver]]:
    return (sorted(fleet.carriers, key=lambda c: c.id), sorted(fleet.trucks, key=lambda t: t.id),
            sorted(fleet.drivers, key=lambda d: d.id))  # fmt: skip


async def test_the_fleet_reads_as_configured(source: FleetSource) -> None:
    fleet = await source.fleet()
    assert sorted(t.unit_number for t in fleet.trucks) == ["101", "102", "201"]
    truck = fleet.truck("#101")
    assert truck is not None and truck.id == "tr_101"  # ids as the config derives them
    assert (truck.equipment, truck.equipment_length_ft) == (EquipmentType.VAN, 53)
    assert truck.home_base is not None and truck.home_base.short() == "Savannah, GA"
    assert (truck.eld_vehicle_id, truck.carrier_id) == ("veh-101", "cr_mc223344")
    carrier = fleet.carrier_of(truck)
    assert carrier is not None and carrier.name == "Pine Road Trucking LLC"
    assert (carrier.mc_number, carrier.dot_number) == ("223344", "3344556")
    driver = fleet.driver_of(truck)
    assert driver is not None and (driver.name, driver.eld_driver_id) == ("Mike", "drv-101")
    assert fleet.driver_by_telegram(DRIVER_MIKE) == driver
    flatbed = fleet.truck("201")
    assert flatbed is not None and flatbed.avoid_states == ["FL"]
    assert flatbed.max_deadhead_miles == 100
    omar = fleet.driver_of(flatbed)
    assert omar is not None and omar.telegram_chat_id is None
    delta = next(c for c in fleet.carriers if c.mc_number == "334455")
    assert [t.unit_number for t in fleet.trucks_of(delta)] == ["201"]


async def test_storage_gives_the_config_snapshot(source: FleetSource) -> None:
    assert by_id(await source.fleet()) == by_id(await ConfigFleet(CONFIG).fleet())


async def test_the_storage_keeps_changes(
    store: FleetStore, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    fleet = await store.fleet()
    reefer = fleet.truck("102")
    lena = next(d for d in fleet.drivers if d.name == "Lena")
    assert reefer is not None
    await store.save_fleet_record(reefer.model_copy(update={"min_rpm": 2.8}))
    extra = Truck(tenant_id=TENANT, unit_number="103", equipment=EquipmentType.VAN,
                  carrier_id="cr_mc223344")  # fmt: skip
    await store.save_fleet_record(extra)
    assert await store.remove_fleet_record("driver", lena.id) is True
    assert await store.remove_fleet_record("driver", lena.id) is False
    kind = request.node.callspec.params["source"]
    reopened = store if kind == "memory" else open_store(kind, tmp_path)  # another process
    after = await reopened.fleet()
    changed = after.truck("102")
    assert changed is not None and changed.min_rpm == 2.8
    assert [t.unit_number for t in after.trucks] == ["101", "102", "103", "201"]
    assert after.driver_of(changed) is None and len(after.drivers) == 2  # Lena is gone
    # importing again restores what the config has and leaves the rest
    saved = await import_fleet(CONFIG, reopened)
    assert saved == {"carrier": 2, "truck": 3, "driver": 3}
    again = await reopened.fleet()
    assert [t.unit_number for t in again.trucks] == ["101", "102", "103", "201"]
    assert len(again.drivers) == 3


async def test_a_unit_or_mc_number_is_kept_once(store: FleetStore) -> None:
    twin = Truck(tenant_id=TENANT, unit_number=" #101", equipment=EquipmentType.REEFER)
    with pytest.raises(ConflictError, match="truck 101"):
        await store.save_fleet_record(twin)
    with pytest.raises(ConflictError, match="carrier 223344"):
        await store.save_fleet_record(Carrier(tenant_id=TENANT, name="Copy", mc_number="223344"))
    fleet = await store.fleet()
    assert len(fleet.trucks) == 3 and len(fleet.carriers) == 2


async def test_tenants_keep_their_own_fleet(
    store: FleetStore, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    kind = request.node.callspec.params["source"]
    if kind == "memory":
        pytest.skip("one memory store per tenant")
    other = open_store(kind, tmp_path, tenant=OTHER)
    assert (await other.fleet()).trucks == []
    stranger = Truck(tenant_id=TENANT, unit_number="999", equipment=EquipmentType.FLATBED)
    with pytest.raises(ValueError, match="belongs to tenant"):
        await other.save_fleet_record(stranger)
    # the same unit and ids in another tenant are not a conflict
    await import_fleet(make_config(tenant_id=OTHER, fleet=FLEET), other)
    assert len((await other.fleet()).trucks) == 3 and len((await store.fleet()).trucks) == 3
