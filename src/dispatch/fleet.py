"""Where the fleet comes from (DISPATCH_FLEET_SOURCE in .env).

`config`: carriers and trucks from the tenant YAML, which holds no people; client
names (CARRIERS) and drivers (DRIVERS) from .env. Ids are derived from MC and unit
numbers, so they stay the same across restarts.
`storage`: the main database keeps the fleet. `dispatch-spike fleet import` copies the
config's fleet into it, with the same ids, so loads booked before the switch keep their
trucks.
"""

from __future__ import annotations

import re
from collections import Counter

from dispatch.config import TenantConfig
from dispatch.domain import Address, Carrier, Driver, Truck
from dispatch.geo.places import split_city_state
from dispatch.ports.fleet import Fleet, FleetRecord, FleetSource, FleetStore, fleet_key
from dispatch.ports.storage import LoadRepository


def _slug(unit: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", unit.casefold()).strip("-") or "x"


def truck_id(unit: str) -> str:
    return f"tr_{_slug(unit)}"


def carrier_id(mc: str) -> str:
    return f"cr_mc{mc}"


def driver_id(unit: str) -> str:
    """The driver of a unit, as the config gives it (one driver per truck)."""
    return f"dr_{_slug(unit)}"


def slug_id(prefix: str, name: str) -> str:
    """An id from a name, for a record that has no number to go by."""
    return f"{prefix}_{_slug(name)}"


def home_address(place: str | None) -> Address | None:
    """A home base from "City, ST"; None if it does not read as one."""
    found = split_city_state(place) if place else None
    return Address(city=found[0], state=found[1]) if found else None


class ConfigFleet:
    """The fleet of the tenant config, with people from .env."""

    def __init__(self, config: TenantConfig) -> None:
        settings, tenant = config.fleet, config.tenant_id
        carriers = [
            Carrier(
                id=carrier_id(c.mc),
                tenant_id=tenant,
                mc_number=c.mc,
                dot_number=c.dot,
                name=settings.carrier_names.get(c.mc) or f"MC {c.mc}",
            )
            for c in settings.carriers
        ]
        drivers_by_unit = {d.unit.casefold(): d for d in settings.drivers}
        trucks, drivers = [], []
        for t in settings.trucks:
            person = drivers_by_unit.get(t.unit.casefold())
            driver = None
            if person is not None:
                driver = Driver(
                    id=driver_id(t.unit),
                    tenant_id=tenant,
                    name=person.name,
                    telegram_chat_id=str(person.telegram_id) if person.telegram_id else None,
                    eld_driver_id=t.eld_driver_id,
                )
                drivers.append(driver)
            trucks.append(
                Truck(
                    id=truck_id(t.unit),
                    tenant_id=tenant,
                    unit_number=t.unit,
                    equipment=t.equipment,
                    equipment_length_ft=t.length_ft,
                    home_base=home_address(t.home),
                    eld_vehicle_id=t.eld_vehicle_id,
                    carrier_id=carrier_id(t.carrier_mc),
                    driver_id=driver.id if driver else None,
                    max_deadhead_miles=t.max_deadhead_miles,
                    min_rpm=t.min_rpm,
                    avoid_states=[s.upper() for s in t.avoid_states],
                )
            )
        self._fleet = Fleet(carriers=carriers, trucks=trucks, drivers=drivers)

    async def fleet(self) -> Fleet:
        return self._fleet


def fleet_store(storage: LoadRepository) -> FleetStore | None:
    """The main storage, if it keeps a fleet."""
    if hasattr(storage, "fleet") and hasattr(storage, "save_fleet_record"):
        return storage  # type: ignore[return-value]
    return None


def fleet_source(config: TenantConfig, storage: LoadRepository) -> FleetSource:
    """The fleet as DISPATCH_FLEET_SOURCE says."""
    if config.fleet.source == "config":
        return ConfigFleet(config)
    store = fleet_store(storage)
    if store is not None:
        return store
    raise ValueError(
        f"DISPATCH_FLEET_SOURCE=storage, but the {type(storage).__name__} storage keeps no "
        "fleet; use DISPATCH_FLEET_SOURCE=config"
    )


async def import_fleet(config: TenantConfig, store: FleetStore) -> Counter[str]:
    """Copy the config's fleet (the tenant YAML, people from .env) into the main
    storage. Records keep their ids: saved again they are updated; records the config
    does not have are left as they are. Returns how many of each kind were saved.

    Trucks go first: a spreadsheet then writes each client and driver into the rows of
    their trucks, in the config's order."""
    fleet = await ConfigFleet(config).fleet()
    saved: Counter[str] = Counter()
    records: list[FleetRecord] = [*fleet.trucks, *fleet.carriers, *fleet.drivers]
    for record in records:
        await store.save_fleet_record(record)
        saved[fleet_key(record)[0]] += 1
    return saved


def fleet_lines(fleet: Fleet) -> list[str]:
    """The fleet in plain lines (no Telegram ids): client, then its trucks."""
    lines = []
    for carrier in fleet.carriers:
        lines.append(f"{carrier.name} (MC {carrier.mc_number or '-'})")
        for truck in fleet.trucks_of(carrier):
            driver = fleet.driver_of(truck)
            who = driver.name if driver else "no driver"
            if driver and not driver.telegram_chat_id:
                who += " (no Telegram)"
            home = f", home {truck.home_base.short()}" if truck.home_base else ""
            lines.append(f"  {truck.label()}: {who}{home}")
    known = {c.id for c in fleet.carriers}
    if strays := [t for t in fleet.trucks if t.carrier_id not in known]:
        lines.append("No client carrier:")
        lines += [f"  {t.label()}" for t in strays]
    return lines + [f"⚠️ {problem}" for problem in fleet.problems]
