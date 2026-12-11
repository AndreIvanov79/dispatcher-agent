"""Vetting rules on carrier profiles, and the mock vetting adapter."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from dispatch.adapters.mock.vetting import MockVetting
from dispatch.adapters.vetting.fmcsa import assess, digits, mask
from dispatch.domain import VettingVerdict
from dispatch.ports.vetting import CarrierProfile

TODAY = date(2026, 12, 10)


def good(**fields: object) -> CarrierProfile:
    data: dict[str, object] = {
        "provider": "test",
        "allowed_to_operate": True,
        "authority_active": True,
        "authority_status": "active",
        "out_of_service": False,
        "safety_rating": "satisfactory",
        "insurance_on_file": True,
        "bipd_on_file_usd": 1_000_000,
        "bipd_required_usd": 750_000,
        "email": "dispatch@example-test-carrier.example",
    }
    data.update(fields)
    return CarrierProfile.model_validate(data)


def test_a_carrier_in_good_standing_passes() -> None:
    assert assess(good(), today=TODAY) == (VettingVerdict.PASS, [])


@pytest.mark.parametrize(
    ("days", "minimum", "expected"),
    [
        (30, 90, (VettingVerdict.WARN, ["authority granted 30 days ago (less than 90)"])),
        (89, 90, (VettingVerdict.WARN, ["authority granted 89 days ago (less than 90)"])),
        (90, 90, (VettingVerdict.PASS, [])),
        (120, 180, (VettingVerdict.WARN, ["authority granted 120 days ago (less than 180)"])),
    ],
)
def test_young_authority_warns(
    days: int, minimum: int, expected: tuple[VettingVerdict, list[str]]
) -> None:
    profile = good(authority_granted_on=TODAY - timedelta(days=days))
    assert assess(profile, min_authority_days=minimum, today=TODAY) == expected


def test_an_unknown_grant_date_does_not_warn() -> None:
    assert assess(good(authority_granted_on=None), today=TODAY) == (VettingVerdict.PASS, [])


def test_what_fmcsa_must_state_fails_when_missing() -> None:
    verdict, reasons = assess(
        good(
            allowed_to_operate=None,
            authority_active=None,
            authority_status=None,
            insurance_on_file=None,
        ),
        today=TODAY,
    )
    assert verdict is VettingVerdict.FAIL
    assert reasons == [
        "FMCSA does not say the carrier is allowed to operate",
        "FMCSA shows no operating authority",
        "no liability (BIPD) insurance on file with FMCSA",
    ]


def test_without_an_email_on_file_the_contact_email_is_not_judged() -> None:
    profile = good(email=None)
    assert assess(profile, contact_email="ops@anywhere.example", today=TODAY) == (
        VettingVerdict.PASS,
        [],
    )


def test_numbers_and_masking() -> None:
    assert digits("MC-9900001") == "9900001" and digits(None) == ""
    url = "https://qc.example/carriers/1?webKey=a%2Bb&size=2"
    assert mask(url) == "https://qc.example/carriers/1?webKey=***&size=2"
    assert mask("key a+b and a%2Bb", "a+b") == "key *** and ***"


# --- the mock ----------------------------------------------------------------------------


async def test_the_mock_keeps_its_last_digit_verdicts() -> None:
    mock = MockVetting()
    verdicts = [(await mock.vet(mc_number=f"990000{d}")).verdict for d in "012"]
    assert verdicts == [VettingVerdict.FAIL, VettingVerdict.WARN, VettingVerdict.PASS]
    report = await mock.vet(mc_number="9900002", contact_email="ops@elsewhere.example")
    assert report.verdict is VettingVerdict.PASS
    assert ("vet", {"mc_number": "9900002", "dot_number": None,
                    "contact_email": "ops@elsewhere.example"}) in mock.calls  # fmt: skip


async def test_the_mock_fills_the_new_fields() -> None:
    mock = MockVetting()
    young = await mock.lookup(mc_number="9900001")
    inactive = await mock.lookup(dot_number="99000010")
    assert young.authority_granted_on == datetime.now(UTC).date() - timedelta(days=30)
    assert (young.allowed_to_operate, young.authority_status) == (True, "active")
    assert (inactive.allowed_to_operate, inactive.authority_status) == (False, "inactive")
    assert young.physical_address and young.physical_address.short() == "Springfield, IL"
    assert young.email == "dispatch@mock-carrier-0001.example"
    assert (young.out_of_service, young.insurance_on_file, young.bipd_on_file_usd) == (
        False,
        True,
        750_000,
    )
    # the shared rules agree with the mock's verdicts
    assert assess(young)[0] is VettingVerdict.WARN
    assert assess(inactive)[0] is VettingVerdict.FAIL
