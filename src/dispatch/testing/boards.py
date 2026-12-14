"""A seeded load board around Savannah, GA for tests, the end-to-end runs and evals.

The cities are real; the loads, brokers and contacts are made up (MC numbers as in the
mock board: the mock vetting fails those ending in 0). Pickups are on 12/14/2026, the
day after truck 101 of the test fleet is marked free in Savannah.
"""

from __future__ import annotations

from typing import Any

PICKUP = "2026-12-14"


def _load(
    external_id: str, origin: str, destination: str, *, rate: int | None, miles: int,
    broker: tuple[str, str, str], pickup: str = PICKUP, delivery: str | None = None,
    equipment: str = "V", weight: int = 38000, length: int | None = 53,
) -> dict[str, Any]:  # fmt: skip
    name, mc, domain = broker
    return {
        "external_id": external_id,
        "origin": origin,
        "destination": destination,
        "pickup_date": pickup,
        "delivery_date": delivery,
        "equipment": equipment,
        "length_ft": length,
        "weight_lbs": weight,
        "rate": rate,
        "miles": miles,
        "broker_name": name,
        "broker_mc": mc,
        "contact": f"{name} (555) 013-{external_id[-4:]}",
        "contact_email": f"loads@{domain}",
        "contact_phone": f"(555) 013-{external_id[-4:]}",
    }


QUILL = ("Quillstone Logistics", "614402", "quillstone-logistics.example")
FERN = ("Fernhollow Freight", "623517", "fernhollow-freight.example")
TALLOW = ("Tallowbrook Brokerage", "638224", "tallowbrook.example")
HARROW = ("Harrowgate Freight", "645093", "harrowgate-freight.example")
BRINDLE = ("Brindlewood Transport", "652786", "brindlewood.example")
MOSS = ("Mossbank Logistics", "689930", "mossbank-logistics.example")  # not active

SAVANNAH_LOADS: list[dict[str, Any]] = [
    _load("SB-1001", "Savannah, GA", "Dallas, TX", rate=2900, miles=1010, broker=QUILL,
          delivery="2026-12-16"),
    _load("SB-1002", "Hinesville, GA", "Atlanta, GA", rate=760, miles=250, broker=FERN,
          delivery="2026-12-15"),
    _load("SB-1003", "Jacksonville, FL", "Charlotte, NC", rate=1150, miles=380, broker=TALLOW,
          delivery="2026-12-15"),
    _load("SB-1004", "Savannah, GA", "Miami, FL", rate=1100, miles=490, broker=HARROW,
          delivery="2026-12-15"),
    _load("SB-1005", "Savannah, GA", "Nashville, TN", rate=None, miles=500, broker=BRINDLE,
          delivery="2026-12-15"),
    _load("SB-1006", "Brunswick, GA", "Orlando, FL", rate=560, miles=260, broker=FERN,
          delivery="2026-12-15"),
    # each of these breaks a rule
    _load("SB-2001", "Savannah, GA", "Chicago, IL", rate=1500, miles=1000, broker=QUILL,
          delivery="2026-12-16"),  # $1.50/mi
    _load("SB-2002", "Charleston, SC", "Boston, MA", rate=2600, miles=1000, broker=MOSS,
          delivery="2026-12-16"),  # the broker's authority is not active
    _load("SB-2003", "Columbia, SC", "Memphis, TN", rate=1400, miles=600, broker=HARROW,
          delivery="2026-12-15"),  # too far to the pickup
    _load("SB-2004", "Savannah, GA", "Richmond, VA", rate=1500, miles=470, broker=TALLOW,
          delivery="2026-12-15", weight=47000),  # too heavy
    _load("SB-2005", "Savannah, GA", "Los Angeles, CA", rate=6200, miles=2450, broker=QUILL,
          delivery="2026-12-15"),  # cannot get there by then
    # other trucks' equipment
    _load("SB-3001", "Savannah, GA", "Tampa, FL", rate=900, miles=300, broker=HARROW,
          delivery="2026-12-15", equipment="F", length=53),  # a 48' flatbed is too short
    _load("SB-3002", "Savannah, GA", "Birmingham, AL", rate=1200, miles=400, broker=BRINDLE,
          delivery="2026-12-15", equipment="F", length=48),
    _load("SB-3003", "Savannah, GA", "Orlando, FL", rate=1050, miles=290, broker=FERN,
          delivery="2026-12-15", equipment="F", length=48),  # Florida: truck 201 avoids it
    # reloads out of the delivery cities
    _load("SB-4001", "Atlanta, GA", "Charlotte, NC", rate=800, miles=245, broker=QUILL,
          pickup="2026-12-15", delivery="2026-12-15"),
    _load("SB-4002", "Atlanta, GA", "Nashville, TN", rate=850, miles=250, broker=TALLOW,
          pickup="2026-12-15", delivery="2026-12-16"),
    _load("SB-4003", "Marietta, GA", "Birmingham, AL", rate=600, miles=165, broker=HARROW,
          pickup="2026-12-16", delivery="2026-12-16"),
    _load("SB-4004", "Dallas, TX", "Houston, TX", rate=750, miles=240, broker=BRINDLE,
          pickup="2026-12-16", delivery="2026-12-16"),
]  # fmt: skip


# The fleet that goes with this board (`fleet` in a tenant config): two client carriers,
# a dry van and a reefer of one and a flatbed of the other. The drivers are placeholders
# (a deployment keeps people in .env); the ELD ids are the mock ELD's.
SAVANNAH_FLEET: dict[str, Any] = {
    "carriers": [{"mc": "223344", "dot": "3344556"}, {"mc": "334455"}],
    "trucks": [
        {"unit": "101", "carrier_mc": "223344", "equipment": "V", "length_ft": 53,
         "home": "Savannah, GA", "eld_vehicle_id": "veh-101", "eld_driver_id": "drv-101"},
        {"unit": "102", "carrier_mc": "223344", "equipment": "R", "length_ft": 53,
         "home": "Atlanta, GA", "eld_vehicle_id": "veh-102", "min_rpm": 2.5},
        {"unit": "201", "carrier_mc": "334455", "equipment": "F", "length_ft": 48,
         "max_deadhead_miles": 100, "avoid_states": ["fl"]},
    ],
    "drivers": [{"name": f"Driver {unit}", "unit": unit} for unit in ("101", "102", "201")],
}  # fmt: skip


def seeded_board(**options: Any) -> dict[str, Any]:
    """A `providers.loadboard` entry that finds these loads."""
    return {"provider": "mock", "options": {"matches": SAVANNAH_LOADS, **options}}
