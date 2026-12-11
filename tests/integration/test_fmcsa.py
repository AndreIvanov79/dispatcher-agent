"""The FMCSA vetting adapter against a fake QCMobile: lookups, rules, errors, the key."""

from __future__ import annotations

import logging
import traceback
from collections.abc import AsyncIterator
from datetime import date
from urllib.parse import quote

import httpx
import pytest

from dispatch.adapters.vetting.fmcsa import FmcsaVetting
from dispatch.config import ProviderConfig
from dispatch.domain import VettingVerdict
from dispatch.ports.base import (
    AuthenticationError,
    NotFoundError,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.registry import create_adapter
from tests.fmcsa_fake import DOT, MC, WEBKEY, FakeQCMobile, authority_record

ENCODED_KEY = quote(WEBKEY, safe="")


@pytest.fixture
def qc(monkeypatch: pytest.MonkeyPatch) -> FakeQCMobile:
    monkeypatch.setenv("FMCSA_WEBKEY", WEBKEY)
    fake = FakeQCMobile()
    fake.add()
    return fake


@pytest.fixture
async def fmcsa(qc: FakeQCMobile) -> AsyncIterator[FmcsaVetting]:
    adapter = FmcsaVetting(tenant_id="test", transport=qc.transport(), retry_delays=(0, 0))
    yield adapter
    await adapter.aclose()


def no_key_in(text: str) -> bool:
    return WEBKEY not in text and ENCODED_KEY not in text


def leaky_error() -> httpx.ConnectError:
    """A transport error whose text carries the request URL, and so the key."""
    url = httpx.URL(f"https://mobile.fmcsa.dot.gov/qc/services/carriers/{DOT}",
                    params={"webKey": WEBKEY})  # fmt: skip
    return httpx.ConnectError(f"cannot connect to {url} (key {WEBKEY})")


# --- lookups -------------------------------------------------------------------------


async def test_a_carrier_in_good_standing_passes(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    report = await fmcsa.vet(dot_number=DOT)
    assert (report.verdict, report.reasons) == (VettingVerdict.PASS, [])
    assert (report.provider, report.dot_number, report.mc_number) == ("fmcsa", DOT, MC)
    assert report.legal_name == "Example Test Carrier LLC"
    assert qc.paths() == [f"carriers/{DOT}", f"carriers/{DOT}/authority", f"carriers/{DOT}/oos"]


async def test_the_profile_carries_what_fmcsa_says(fmcsa: FmcsaVetting) -> None:
    profile = await fmcsa.lookup(dot_number=DOT)
    assert profile.model_dump(exclude={"physical_address"}) == {
        "provider": "fmcsa",
        "mc_number": MC,  # from the authority record
        "dot_number": DOT,
        "legal_name": "Example Test Carrier LLC",
        "dba_name": "Example Test",
        "allowed_to_operate": True,
        "authority_active": True,
        "authority_status": "active",
        "authority_granted_on": None,  # QCMobile documents no grant date
        "out_of_service": False,
        "out_of_service_date": None,
        "safety_rating": "satisfactory",
        "safety_rating_date": date(2019, 5, 14),
        "insurance_on_file": True,
        "bipd_on_file_usd": 1_000_000,
        "bipd_required_usd": 750_000,
        "phone": "(555) 010-0142",
        "email": "dispatch@example-test-carrier.example",
    }
    address = profile.physical_address
    assert address is not None
    assert (address.line1, address.short(), address.postal_code, address.country) == (
        "100 Example Rd",
        "Springfield, IL",
        "62701",
        "US",
    )


async def test_an_mc_number_is_resolved_to_its_dot_number(
    fmcsa: FmcsaVetting, qc: FakeQCMobile
) -> None:
    report = await fmcsa.vet(mc_number=f"MC-{MC}")
    assert (report.verdict, report.mc_number, report.dot_number) == (VettingVerdict.PASS, MC, DOT)
    assert qc.paths()[:2] == [f"carriers/docket-number/{MC}", f"carriers/{DOT}"]


async def test_an_mc_number_of_another_dot_number_fails(fmcsa: FmcsaVetting) -> None:
    report = await fmcsa.vet(mc_number=MC, dot_number="99000002")
    assert report.verdict is VettingVerdict.FAIL
    assert report.reasons == [f"MC {MC} belongs to DOT {DOT}, not 99000002"]


async def test_the_documented_zip_and_alternative_spellings_are_read(
    fmcsa: FmcsaVetting, qc: FakeQCMobile
) -> None:
    qc.add(allowToOperate=None, allowedToOperate="Y", phyZip=None, phyZipcode="62702")
    profile = await fmcsa.lookup(dot_number=DOT)
    assert profile.allowed_to_operate is True
    assert profile.physical_address and profile.physical_address.postal_code == "62702"


async def test_a_number_without_digits_is_refused(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    with pytest.raises(ValueError, match="MC or DOT"):
        await fmcsa.lookup(mc_number="MC-")
    assert qc.requests == []


# --- rules over QCMobile answers -------------------------------------------------------

FAILS = {
    "not allowed to operate": (
        {"allowToOperate": "N"},
        "FMCSA does not allow the carrier to operate",
    ),
    "no word on operating": (
        {"allowToOperate": None},
        "FMCSA does not say the carrier is allowed to operate",
    ),
    "authority inactive": (
        {"commonAuthorityStatus": "I"},
        "no active operating authority (FMCSA: inactive)",
    ),
    "broker authority only": (
        {"commonAuthorityStatus": "N", "brokerAuthorityStatus": "A"},
        "no active operating authority (FMCSA: none)",
    ),
    "out of service": (
        {"outOfService": "Y", "outOfServiceDate": "02/03/2026", "allowToOperate": "N"},
        "out-of-service order since 02/03/2026",
    ),
    "unsatisfactory rating": ({"safetyRating": "U"}, "safety rating is Unsatisfactory"),
    "no insurance amount": (
        {"bipdInsuranceOnFile": None},
        "no liability (BIPD) insurance on file with FMCSA",
    ),
    "zero insurance": (
        {"bipdInsuranceOnFile": "0"},
        "no liability (BIPD) insurance on file with FMCSA",
    ),
    "insurance below required": (
        {"bipdInsuranceOnFile": "300"},
        "liability (BIPD) insurance on file $300,000 is below the required $750,000",
    ),
}


@pytest.mark.parametrize("case", FAILS)
async def test_fail_rules(case: str, fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    fields, reason = FAILS[case]
    qc.add(**fields)
    status = fields.get("commonAuthorityStatus")
    if status:  # the authority endpoint says the same as the carrier record
        qc.authority[DOT] = [
            authority_record(commonAuthorityStatus=status, brokerAuthorityStatus="A")
        ]
    report = await fmcsa.vet(dot_number=DOT)
    assert report.verdict is VettingVerdict.FAIL
    assert reason in report.reasons


async def test_an_out_of_service_record_fails(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.oos[DOT] = [{"outOfService": "Y", "outOfServiceDate": "11/20/2026"}]
    report = await fmcsa.vet(dot_number=DOT)
    assert report.verdict is VettingVerdict.FAIL
    assert report.reasons == ["out-of-service order since 11/20/2026"]


async def test_an_unflagged_out_of_service_record_does_not_fail(
    fmcsa: FmcsaVetting, qc: FakeQCMobile
) -> None:
    qc.oos[DOT] = [{"outOfServiceDate": "01/15/2024"}]  # e.g. a lifted order
    profile = await fmcsa.lookup(dot_number=DOT)
    assert (profile.out_of_service, profile.out_of_service_date) == (False, None)


async def test_no_authority_anywhere_fails(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.add(mc=None, commonAuthorityStatus=None, contractAuthorityStatus=None)
    qc.authority.pop(DOT)
    report = await fmcsa.vet(dot_number=DOT)
    assert report.verdict is VettingVerdict.FAIL
    assert report.reasons == ["FMCSA shows no operating authority"]
    assert report.mc_number is None


async def test_a_conditional_rating_warns(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.add(safetyRating="C")
    report = await fmcsa.vet(dot_number=DOT)
    assert (report.verdict, report.reasons) == (
        VettingVerdict.WARN,
        ["safety rating is Conditional"],
    )


@pytest.mark.parametrize(
    ("on_file", "contact", "warning"),
    [
        ("dispatch@example-test-carrier.example", "ops@example-test-carrier.example", None),
        ("dispatch@example-test-carrier.example", "Ops@Mail.Example-Test-Carrier.example", None),
        (
            "dispatch@example-test-carrier.example",
            "dispatch@examp1e-test-carrier.example",
            "contact email domain examp1e-test-carrier.example differs from "
            "example-test-carrier.example on file with FMCSA",
        ),
        ("fake.test.carrier.0001@gmail.com", "Fake.Test.Carrier.0001@gmail.com", None),
        (
            "fake.test.carrier.0001@gmail.com",
            "fake.test.carrier.0002@gmail.com",
            "contact email differs from the gmail.com address on file with FMCSA",
        ),
    ],
)
async def test_a_contact_email_unlike_the_one_on_file_warns(
    on_file: str, contact: str, warning: str | None, fmcsa: FmcsaVetting, qc: FakeQCMobile
) -> None:
    qc.add(emailAddress=on_file)
    report = await fmcsa.vet(dot_number=DOT, contact_email=contact)
    if warning is None:
        assert (report.verdict, report.reasons) == (VettingVerdict.PASS, [])
    else:
        assert (report.verdict, report.reasons) == (VettingVerdict.WARN, [warning])


async def test_failures_come_before_warnings(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.add(safetyRating="C", bipdInsuranceOnFile="0")
    report = await fmcsa.vet(dot_number=DOT, contact_email="ops@elsewhere.example")
    assert report.verdict is VettingVerdict.FAIL
    assert report.reasons[0] == "no liability (BIPD) insurance on file with FMCSA"
    assert report.reasons[1:] == [
        "safety rating is Conditional",
        "contact email domain elsewhere.example differs from "
        "example-test-carrier.example on file with FMCSA",
    ]


# --- not found and errors --------------------------------------------------------------


async def test_an_unknown_dot_number_is_not_found(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    with pytest.raises(NotFoundError, match="99000009"):
        await fmcsa.lookup(dot_number="99000009")
    qc.unknown_dot_status = 200  # "content": null
    with pytest.raises(NotFoundError, match="FMCSA has no carrier with DOT 99000009"):
        await fmcsa.vet(dot_number="99000009")


@pytest.mark.parametrize("status", [200, 404])
async def test_an_unknown_mc_number_is_not_found(
    status: int, fmcsa: FmcsaVetting, qc: FakeQCMobile
) -> None:
    qc.unknown_mc_status = status
    with pytest.raises(NotFoundError, match="FMCSA has no carrier with MC 9900009"):
        await fmcsa.vet(mc_number="9900009")


async def test_a_missing_key_names_the_variable(
    fmcsa: FmcsaVetting, qc: FakeQCMobile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FMCSA_WEBKEY")
    with pytest.raises(AuthenticationError, match="FMCSA_WEBKEY"):
        await fmcsa.vet(dot_number=DOT)
    assert qc.requests == []


async def test_a_wrong_key_is_refused_without_showing_it(
    fmcsa: FmcsaVetting, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FMCSA_WEBKEY", "wrong+key")
    with pytest.raises(AuthenticationError, match="FMCSA_WEBKEY") as caught:
        await fmcsa.vet(dot_number=DOT)
    assert "wrong" not in str(caught.value)


async def test_a_403_may_be_the_network(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.fail = [httpx.Response(403, text="<html>403 Forbidden</html>")]
    with pytest.raises(AuthenticationError, match="blocks this network"):
        await fmcsa.lookup(dot_number=DOT)


async def test_transient_errors_are_retried(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.fail = [
        httpx.Response(503),
        httpx.ConnectError("connection refused"),
        httpx.Response(200, json={"content": {"carrier": qc.carriers[DOT]}}),
        httpx.Response(429, headers={"Retry-After": "0"}),
    ]
    report = await fmcsa.vet(dot_number=DOT)
    assert report.verdict is VettingVerdict.PASS
    assert len(qc.requests) == 6  # 3 tries for the carrier, 2 for authority, 1 for oos


async def test_retries_run_out(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.fail = [httpx.Response(500)] * 3
    with pytest.raises(ProviderUnavailableError, match=f"FMCSA carriers/{DOT}: HTTP 500"):
        await fmcsa.lookup(dot_number=DOT)
    assert len(qc.requests) == 3  # the first try and two retries


async def test_other_client_errors_are_not_retried(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.fail = [httpx.Response(400, text="Bad request")]
    with pytest.raises(PortError, match="HTTP 400 Bad request"):
        await fmcsa.lookup(dot_number=DOT)
    assert len(qc.requests) == 1


async def test_an_answer_that_is_not_json(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    qc.fail = [httpx.Response(200, text="<html>maintenance</html>")]
    with pytest.raises(PortError, match="not JSON"):
        await fmcsa.lookup(dot_number=DOT)


# --- the key stays out of logs and errors ------------------------------------------------


async def test_the_key_is_sent_encoded(fmcsa: FmcsaVetting, qc: FakeQCMobile) -> None:
    await fmcsa.lookup(dot_number=DOT)
    assert f"webKey={ENCODED_KEY}" in str(qc.requests[0].url)


async def test_the_key_never_reaches_the_log(
    fmcsa: FmcsaVetting, qc: FakeQCMobile, caplog: pytest.LogCaptureFixture
) -> None:
    qc.fail = [httpx.Response(503), leaky_error()]
    with caplog.at_level(logging.DEBUG):
        await fmcsa.vet(dot_number=DOT)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "HTTP Request: GET" in text and "webKey=***" in text  # httpx's request log
    assert "retrying" in text
    assert no_key_in(text) and no_key_in(caplog.text)


async def test_the_key_never_reaches_an_exception(
    fmcsa: FmcsaVetting, qc: FakeQCMobile, caplog: pytest.LogCaptureFixture
) -> None:
    qc.fail = [leaky_error() for _ in range(3)]
    qc.fail.append(httpx.Response(400, text=f"Bad request: webKey {WEBKEY} unknown"))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderUnavailableError) as unavailable:
            await fmcsa.lookup(dot_number=DOT)
        with pytest.raises(PortError) as bad_request:
            await fmcsa.lookup(dot_number=DOT)
    for caught in (unavailable.value, bad_request.value):
        shown = "".join(traceback.format_exception(caught))
        assert no_key_in(f"{caught} {caught!r} {shown}")
        assert caught.__cause__ is None and caught.__context__ is None
    assert "cannot connect to" in str(unavailable.value)
    assert no_key_in(caplog.text)


# --- registry --------------------------------------------------------------------------


async def test_the_registry_builds_it_from_tenant_options() -> None:
    options = {"min_authority_days": 120, "retry_delays": [1, 2]}
    config = ProviderConfig(provider="fmcsa", options=options)
    adapter = create_adapter(Port.VETTING, config, tenant_id="test")
    assert isinstance(adapter, FmcsaVetting)
    assert (adapter.min_authority_days, adapter.retry_delays) == (120, (1, 2))
    await adapter.aclose()
