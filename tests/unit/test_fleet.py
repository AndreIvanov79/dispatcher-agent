"""The fleet a dispatch service runs: trucks in the config, people from .env."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from dispatch.availability import parse_free, when_local
from dispatch.cli import _fleet_import, _fleet_show
from dispatch.config import FleetSettings, TenantConfig, carriers_from_env, drivers_from_env
from dispatch.domain import Availability
from dispatch.fleet import ConfigFleet, fleet_source
from dispatch.geo.places import locate, nearest_place
from dispatch.registry import build_providers
from dispatch.settings import Settings
from tests.conftest import DRIVER_MIKE, FLEET, make_config
from tests.sheets_fake import FakeWorksheet

EXAMPLE = Path("config/tenant.example.yaml")
YAML_FLEET = """
fleet:
  carriers: [{mc: "223344"}]
  trucks:
    - {unit: "101", carrier_mc: "223344", equipment: V, length_ft: 53}
"""


def test_drivers_and_client_names_come_from_env() -> None:
    drivers = drivers_from_env("Mike:3001:101, Omar::201")
    assert [(d.name, d.telegram_id, d.unit) for d in drivers] == [
        ("Mike", 3001, "101"),
        ("Omar", None, "201"),
    ]
    assert carriers_from_env("223344:Pine Road Trucking, LLC; 334455:Delta") == {
        "223344": "Pine Road Trucking, LLC",
        "334455": "Delta",
    }
    assert drivers_from_env(None) == [] and carriers_from_env("") == {}
    for bad in ("Mike", "Mike:3001", "Mike:abc:101", ":3001:101", "Mike:1:2:3"):
        with pytest.raises(ValueError, match="Name:telegram_id:unit"):
            drivers_from_env(bad)
    for bad in ("Pine Road", "MC223344:Pine", "223344:"):
        with pytest.raises(ValueError, match="MC:Name"):
            carriers_from_env(bad)


def test_the_yaml_holds_trucks_and_env_the_people_and_switches(tmp_path: Path) -> None:
    path = tmp_path / "tenant.yaml"
    path.write_text(EXAMPLE.read_text() + YAML_FLEET)
    env = {
        "DRIVERS": "Mike:3001:101",
        "CARRIERS": "223344:Pine Road Trucking",
        "DISPATCH_DRIVER_MESSAGES": "driver",
    }
    cfg = TenantConfig.from_yaml(path, environ=env)
    assert cfg.fleet.source == "config"
    assert cfg.fleet.carrier_names == {"223344": "Pine Road Trucking"}
    assert [d.name for d in cfg.fleet.drivers] == ["Mike"]
    assert cfg.truck_dispatch.driver_messages == "driver"
    assert TenantConfig.from_yaml(path, environ={}).truck_dispatch.driver_messages == "dispatcher"
    with pytest.raises(ValidationError):
        TenantConfig.from_yaml(path, environ={"DISPATCH_FLEET_SOURCE": "sheets"})


@pytest.mark.parametrize(
    "extra",
    [
        "    - {unit: '102', carrier_mc: '223344', equipment: V, driver: Mike}\n",
        "  carrier_names: {'223344': Pine}\n",
        "  source: storage\n",
    ],
)
def test_people_and_switches_in_the_yaml_are_refused(tmp_path: Path, extra: str) -> None:
    path = tmp_path / "tenant.yaml"
    path.write_text(EXAMPLE.read_text() + YAML_FLEET + extra)
    with pytest.raises(ValueError, match=r"\.env"):
        TenantConfig.from_yaml(path, environ={})
    named = YAML_FLEET.replace('{mc: "223344"}', '{mc: "223344", name: Pine}')
    path.write_text(EXAMPLE.read_text() + named)
    with pytest.raises(ValueError, match=r"names and contacts go to \.env"):
        TenantConfig.from_yaml(path, environ={})


def test_the_fleet_must_hang_together() -> None:
    with pytest.raises(ValidationError, match=r"carrier_mc not in fleet\.carriers"):
        FleetSettings.model_validate(
            {"trucks": [{"unit": "1", "carrier_mc": "999", "equipment": "V"}]}
        )
    with pytest.raises(ValidationError, match="unit numbers must be unique"):
        FleetSettings.model_validate({**FLEET, "trucks": [FLEET["trucks"][0]] * 2})
    with pytest.raises(ValidationError, match="no truck with unit"):
        FleetSettings.model_validate(
            {**FLEET, "drivers": [{"name": "Zed", "telegram_id": 1, "unit": "999"}]}
        )
    with pytest.raises(ValidationError, match="should match pattern"):
        FleetSettings.model_validate({"carriers": [{"mc": "MC223344"}]})


async def test_the_config_fleet_joins_trucks_people_and_carriers() -> None:
    fleet = await ConfigFleet(make_config(fleet=FLEET)).fleet()
    truck = fleet.truck("#101")
    assert truck is not None and truck.id == "tr_101"  # the same id across restarts
    assert fleet.truck("TR_101") is truck and fleet.truck("999") is None
    carrier = fleet.carrier_of(truck)
    assert carrier is not None and (carrier.name, carrier.mc_number) == (
        "Pine Road Trucking LLC",
        "223344",
    )
    driver = fleet.driver_of(truck)
    assert driver is not None and driver.name == "Mike"
    assert fleet.driver_by_telegram(DRIVER_MIKE) is driver
    assert [t.unit_number for t in fleet.trucks_of(carrier)] == ["101", "102"]
    flatbed = fleet.truck("201")
    assert flatbed is not None and flatbed.avoid_states == ["FL"]
    assert flatbed.max_deadhead_miles == 100 and flatbed.label() == "truck 201 (48' Flatbed)"
    omar = fleet.driver_of(flatbed)
    assert omar is not None and omar.telegram_chat_id is None
    assert truck.home_base is not None and truck.home_base.state == "GA"


async def test_a_carrier_without_a_name_in_env_goes_by_its_mc() -> None:
    fleet = await ConfigFleet(make_config(fleet={**FLEET, "carrier_names": {}})).fleet()
    assert [c.name for c in fleet.carriers] == ["MC 223344", "MC 334455"]


def test_the_providers_carry_the_fleet_and_storage_must_keep_one() -> None:
    assert isinstance(build_providers(make_config(fleet=FLEET)).fleet, ConfigFleet)
    config = make_config(fleet={**FLEET, "source": "storage"})
    memory = build_providers(make_config()).storage
    assert fleet_source(config, memory) is memory
    sheet = {"provider": "gsheets", "options": {"sheet": FakeWorksheet(), "retry_delays": ()}}
    sheets = build_providers(make_config(storage=sheet)).storage
    assert fleet_source(config, sheets) is sheets  # its Fleet tab

    class LoadsOnly:  # a storage of someone's that keeps loads and nothing else
        async def get(self, load_id: str) -> None: ...

    with pytest.raises(ValueError, match="the LoadsOnly storage keeps no fleet"):
        fleet_source(config, LoadsOnly())  # type: ignore[arg-type]


async def test_the_cli_imports_the_config_fleet_and_shows_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sqlite = {"provider": "sqlite", "options": {"path": str(tmp_path / "loads.sqlite")}}
    config = make_config(storage=sqlite, fleet=FLEET)
    args, settings = argparse.Namespace(), Settings()
    await _fleet_import(args, settings, config)
    assert capsys.readouterr().out.splitlines() == [
        "saved to the sqlite storage: 2 client carriers, 3 trucks, 3 drivers",
        "the worker reads it with DISPATCH_FLEET_SOURCE=storage in .env",
    ]
    stored = make_config(storage=sqlite, fleet={"source": "storage"})  # no trucks in the YAML
    await _fleet_show(args, settings, stored)
    shown = capsys.readouterr().out
    assert shown.splitlines() == [
        "fleet from the main database (DISPATCH_FLEET_SOURCE=storage):",
        "Pine Road Trucking LLC (MC 223344)",
        "  truck 101 (53' Dry van): Mike, home Savannah, GA",
        "  truck 102 (53' Reefer): Lena, home Atlanta, GA",
        "Delta Owner Ops (MC 334455)",
        "  truck 201 (48' Flatbed): Omar (no Telegram)",
    ]
    assert str(DRIVER_MIKE) not in shown  # Telegram ids stay out
    with pytest.raises(SystemExit, match=r"no fleet\.trucks to import"):
        await _fleet_import(args, settings, stored)


NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)


def test_free_reads_unit_place_and_local_time() -> None:
    now = parse_free("/free 101 savannah, ga", NOW)
    assert (now.unit, now.place, now.available_from) == ("101", "Savannah, GA", NOW)
    later = parse_free("/free@bot #101 Savannah GA 12/15 08:00", NOW)
    assert later.available_from == datetime(2026, 12, 15, 13, 0, tzinfo=UTC)  # 08:00 EST
    day = parse_free("/free 101 Dallas, TX 12/14", NOW)
    assert day.available_from == datetime(2026, 12, 14, 6, 0, tzinfo=UTC)  # midnight CST
    january = parse_free("/free 101 Dallas, TX 1/3 09:30", NOW)
    assert january.available_from.year == 2027
    past = parse_free("/free 101 Dallas, TX 12/11", NOW)
    assert past.available_from == NOW  # free already
    eld = parse_free("/free 101 12/15 08:00", NOW)  # where its ELD shows it
    assert (eld.place, eld.available_from) == (None, None)
    assert eld.at("Dallas, TX", NOW).available_from == datetime(2026, 12, 15, 14, tzinfo=UTC)


def test_a_position_is_named_by_the_nearest_place() -> None:
    assert nearest_place(locate("Savannah, GA")) == "Savannah, GA"
    assert nearest_place(locate("Dallas, TX")) == "Dallas, TX"


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("/free", "Usage"),
        ("/free 101 12/15 25:00", "No such date"),
        ("/free 101 Nowhere", "City, ST"),
        ("/free 101 Smallville, KS", "don't know"),
        ("/free 101 Dallas, TX 08:00", "date with the time"),
        ("/free 101 Dallas, TX 2/30", "No such date"),
        ("/free 101 Dallas, TX 12/15 25:00", "No such date"),
    ],
)
def test_free_says_what_to_fix(text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_free(text, NOW)


def test_times_are_shown_where_the_truck_is() -> None:
    item = Availability(tenant_id="t", truck_id="tr_101", unit_number="101",
                        place="Dallas, TX", available_from=NOW)  # fmt: skip
    assert when_local(item, NOW) == "now"
    later = item.model_copy(update={"available_from": datetime(2026, 12, 15, 14, tzinfo=UTC)})
    assert when_local(later, NOW) == "12/15 08:00 CST"
