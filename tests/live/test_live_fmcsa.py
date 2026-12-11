"""FMCSA QCMobile for real, read-only. Free.

Needs FMCSA_WEBKEY: a QCMobile web key from https://mobile.fmcsa.dot.gov/QCDevsite
(sign in with Login.gov, then ask for a key). With the key alone the wrong-key and
not-found answers are checked. DISPATCH_TEST_FMCSA_DOT and/or DISPATCH_TEST_FMCSA_MC
name a carrier to look up; any carrier's numbers will do (SAFER shows them).

`pytest -m live -s tests/live/test_live_fmcsa.py` also prints which of the field
names the adapter assumes (the ones FMCSA's docs pages do not list) a real answer
carries: names only, never values or the key.

FMCSA's site refuses some networks outright (HTTP 403 even for its docs pages); then
every test here fails with AuthenticationError "... or FMCSA blocks this network".
httpx honours HTTPS_PROXY for a way out.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import pytest
from dotenv import load_dotenv

from dispatch.adapters.vetting import fmcsa as qc
from dispatch.adapters.vetting.fmcsa import FmcsaVetting, digits
from dispatch.domain import VettingVerdict
from dispatch.ports.base import AuthenticationError, NotFoundError

pytestmark = pytest.mark.live
load_dotenv(override=False)

HAS_KEY = bool(os.environ.get("FMCSA_WEBKEY", "").strip())
DOT = digits(os.environ.get("DISPATCH_TEST_FMCSA_DOT"))
MC = digits(os.environ.get("DISPATCH_TEST_FMCSA_MC"))
UNKNOWN_DOT = "99000001"  # above any DOT number FMCSA has issued

# The names the docs pages list; everything else the adapter reads is an assumption.
DOCUMENTED = {"allowToOperate", "outOfService", "outOfServiceDate", "dotNumber", "mcNumber",
              "legalName", "dbaName", "phyStreet", "phyCity", "phyState", "phyZip",
              "phyCountry", "telephone"}  # fmt: skip
ASSUMED_CARRIER = {
    *qc._ALLOWED, *qc._OOS_DATE, *qc._ZIP, *qc._AUTHORITY_STATUS, qc._SAFETY_RATING,
    qc._SAFETY_RATING_DATE, qc._BIPD_ON_FILE, qc._BIPD_REQUIRED, *qc._EMAIL,
} - DOCUMENTED  # fmt: skip
ASSUMED_AUTHORITY = {*qc._AUTHORITY_STATUS, qc._DOCKET, qc._DOCKET_PREFIX}


@pytest.fixture
async def fmcsa() -> AsyncIterator[FmcsaVetting]:
    if not HAS_KEY:
        pytest.skip("FMCSA_WEBKEY not set")
    adapter = FmcsaVetting(tenant_id="live", retry_delays=(2.0,))
    yield adapter
    await adapter.aclose()


def need_carrier() -> None:
    if not (DOT or MC):
        pytest.skip("DISPATCH_TEST_FMCSA_DOT or DISPATCH_TEST_FMCSA_MC not set")


async def test_a_wrong_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    if not HAS_KEY:
        pytest.skip("FMCSA_WEBKEY not set")
    monkeypatch.setenv("DISPATCH_TEST_FMCSA_WRONG_KEY", "not-a-real-key")
    adapter = FmcsaVetting(tenant_id="live", webkey_env="DISPATCH_TEST_FMCSA_WRONG_KEY")
    try:
        with pytest.raises(AuthenticationError):
            await adapter.lookup(dot_number=DOT or UNKNOWN_DOT)
    finally:
        await adapter.aclose()


async def test_an_unknown_dot_number_is_not_found(fmcsa: FmcsaVetting) -> None:
    with pytest.raises(NotFoundError):
        await fmcsa.lookup(dot_number=UNKNOWN_DOT)


async def test_looks_up_and_vets_a_carrier(fmcsa: FmcsaVetting) -> None:
    need_carrier()
    profile = await fmcsa.lookup(dot_number=DOT, mc_number=MC)
    assert profile.dot_number and profile.legal_name
    if DOT:
        assert profile.dot_number == DOT
    assert profile.allowed_to_operate is not None, "allowToOperate not read"
    if profile.bipd_required_usd:  # amounts are assumed to be in thousands of USD
        assert profile.bipd_required_usd >= 10_000, profile.bipd_required_usd
    report = await fmcsa.vet(dot_number=DOT, mc_number=MC)
    assert report.verdict in set(VettingVerdict)
    assert report.dot_number == profile.dot_number


async def test_report_which_assumed_field_names_are_real(fmcsa: FmcsaVetting) -> None:
    need_carrier()
    dot = DOT or await fmcsa._dot_for_mc(MC)
    answers = {part: await fmcsa._get(f"carriers/{dot}{part}", missing_ok=True)
               for part in ("", "/authority", "/oos")}  # fmt: skip
    for part, body in answers.items():
        print(f"\ncarriers/<dot>{part}: {shape(body)}")
    carrier = qc._records(qc._content(answers[""]), qc._CARRIER_WRAPPER)[0]
    authority = qc._records(qc._content(answers["/authority"]), qc._AUTHORITY_WRAPPER)
    oos = qc._records(qc._content(answers["/oos"]), qc._OOS_WRAPPER)
    print("carrier keys:", sorted(carrier))
    print("documented but absent:", sorted(DOCUMENTED - set(carrier)))
    print("assumed and present:", sorted(ASSUMED_CARRIER & set(carrier)))
    print("assumed and absent:", sorted(ASSUMED_CARRIER - set(carrier)))
    print("authority keys:", sorted({k for r in authority for k in r}))
    print("authority assumed and absent:",
          sorted(ASSUMED_AUTHORITY - {k for r in authority for k in r}))  # fmt: skip
    print("oos keys:", sorted({k for r in oos for k in r}))


def shape(body: Any) -> str:
    """The wrapper structure of an answer: keys and list lengths, no values."""
    if isinstance(body, dict):
        inner = {k: shape(v) if isinstance(v, (dict, list)) else "…" for k, v in body.items()}
        return "{" + ", ".join(f"{k}: {v}" for k, v in inner.items()) + "}"
    if isinstance(body, list):
        return f"[{len(body)} × {shape(body[0])}]" if body else "[]"
    return type(body).__name__
