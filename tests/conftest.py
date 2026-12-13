from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dispatch.config import TenantConfig
from dispatch.ports.mail import MailMessage

TESTS = Path(__file__).parent
FIXTURES = TESTS / "fixtures"


# A deployment's own credentials and people (.env). Live test modules load .env at
# import, so every other test runs with these removed: offline tests never see them.
DEPLOYMENT_ENV = (
    "DISPATCHERS",
    "GMAIL_CLIENT_ID",
    "GMAIL_CLIENT_SECRET",
    "GMAIL_REFRESH_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_GROUP_CHAT_ID",
    "IMAP_USERNAME",
    "IMAP_PASSWORD",
    "FMCSA_WEBKEY",
)


@pytest.fixture(autouse=True)
def _no_deployment_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is None:
        for name in DEPLOYMENT_ENV:
            monkeypatch.delenv(name, raising=False)


def fixture_text(name: str) -> str:
    return (FIXTURES / "emails" / name).read_text(encoding="utf-8")


def golden(name: str) -> dict[str, Any]:
    return json.loads((TESTS / "evals" / "golden" / f"{name}.json").read_text(encoding="utf-8"))


def make_config(**overrides: Any) -> TenantConfig:
    data: dict[str, Any] = {
        "tenant_id": "test",
        "company": {"name": "Acme Freight LLC", "contact": "(555) 010-0100"},
        "storage": {"provider": "memory"},
        "providers": {
            port: [{"provider": "mock"}]
            for port in ("mail", "loadboard", "rates", "mileage", "vetting", "messaging")
        },
        "policies": {
            "default_external": "approve",
            "actions": {
                "post_load": {
                    "mode": "approve",
                    "deny_if": [{"arg": "rate", "op": "gt", "value": 10000}],
                }
            },
        },
    }
    data.update(overrides)
    return TenantConfig.model_validate(data)


# A dispatch service's fleet for tests: two client carriers, three trucks. The people
# are made up and, as in a deployment, kept apart from the trucks (.env in real use).
DRIVER_MIKE, DRIVER_LENA = 3001, 3002
FLEET: dict[str, Any] = {
    "carriers": [{"mc": "223344", "dot": "3344556"}, {"mc": "334455"}],
    "trucks": [
        {"unit": "101", "carrier_mc": "223344", "equipment": "V", "length_ft": 53,
         "home": "Savannah, GA", "eld_vehicle_id": "veh-101", "eld_driver_id": "drv-101"},
        {"unit": "102", "carrier_mc": "223344", "equipment": "R", "length_ft": 53,
         "home": "Atlanta, GA", "eld_vehicle_id": "veh-102", "min_rpm": 2.5},
        {"unit": "201", "carrier_mc": "334455", "equipment": "F", "length_ft": 48,
         "max_deadhead_miles": 100, "avoid_states": ["fl"]},
    ],
    "carrier_names": {"223344": "Pine Road Trucking LLC", "334455": "Delta Owner Ops"},
    "drivers": [
        {"name": "Mike", "telegram_id": DRIVER_MIKE, "unit": "101"},
        {"name": "Lena", "telegram_id": DRIVER_LENA, "unit": "102"},
        {"name": "Omar", "unit": "201"},  # has not written to the bot yet
    ],
}  # fmt: skip


def make_email(body: str, message_id: str = "<tender-1@example>") -> MailMessage:
    return MailMessage(
        message_id=message_id,
        sender="tenders@example-brewing.example",
        subject="Tender - BRW1 - TAUNTON, MA",
        body_text=body,
        received_at=datetime(2025, 3, 27, 18, 58, tzinfo=UTC),
    )


@pytest.fixture
def config() -> TenantConfig:
    return make_config()


@pytest.fixture
def tender_text() -> str:
    return fixture_text("tender_starred_anon.txt")
