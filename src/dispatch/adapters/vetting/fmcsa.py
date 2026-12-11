"""FMCSA QCMobile: carrier lookup by MC or DOT number, and vetting rules.

    providers:
      vetting:
        - provider: fmcsa
          options:
            webkey_env: FMCSA_WEBKEY   # QCMobile web key (.env), from the FMCSA developer site
            min_authority_days: 90

The key lives in .env only; the YAML names the variable.

Field names come from FMCSA's pages: https://mobile.fmcsa.dot.gov/QCDevsite/docs/qcApi
(endpoints) and .../docs/apiElements (response elements). Names those pages do not
list are marked "unconfirmed"; tests/live/test_live_fmcsa.py reports which of them a
real answer carries. The docs also note that elements "only appear if they have
value", so a missing insurance amount is read as nothing on file.

The web key is the `webKey` query parameter, so it is part of every request URL:
httpx's request log is masked, and no error message carries a URL or the key.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Any, ClassVar
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from dispatch.domain import Address, VettingReport, VettingVerdict
from dispatch.ports.base import (
    AuthenticationError,
    Capability,
    NotFoundError,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.ports.vetting import CarrierProfile
from dispatch.registry import register

log = logging.getLogger(__name__)

BASE_URL = "https://mobile.fmcsa.dot.gov/qc/services/"

# --- keeping the key out of logs and errors -----------------------------------------

_WEBKEY_IN_TEXT = re.compile(r"(webkey=)[^&\s\"'<>]*", re.IGNORECASE)


def mask(text: str, *secrets: str) -> str:
    """`text` with any webKey=... value and each secret (raw or URL-encoded) replaced."""
    text = _WEBKEY_IN_TEXT.sub(r"\1***", text)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***").replace(quote(secret, safe=""), "***")
    return text


class _MaskWebKey(logging.Filter):
    """httpx logs every request URL at INFO ("HTTP Request: GET https://...?webKey=...")."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                mask(str(a)) if isinstance(a, (str, httpx.URL)) else a for a in record.args
            )
        if isinstance(record.msg, str):
            record.msg = mask(record.msg)
        return True


logging.getLogger("httpx").addFilter(_MaskWebKey())

# --- reading QCMobile answers --------------------------------------------------------

# Not on the docs pages (unconfirmed): the `content` wrapper around every answer, and the
# per-item wrappers "carrier", "carrierAuthority" and "oos". Both forms are accepted.
_CARRIER_WRAPPER = "carrier"
_AUTHORITY_WRAPPER = "carrierAuthority"
_OOS_WRAPPER = "oos"

# Documented: allowToOperate, outOfService, outOfServiceDate, dotNumber, mcNumber,
# legalName, dbaName, phyStreet, phyCity, phyState, phyZip, phyCountry, telephone.
_ALLOWED = ("allowToOperate", "allowedToOperate")  # second spelling unconfirmed
_OOS_DATE = ("outOfServiceDate", "oosDate")  # second spelling unconfirmed
_ZIP = ("phyZip", "phyZipcode")  # second spelling unconfirmed
# Unconfirmed: none of these is on the docs pages.
_AUTHORITY_STATUS = ("commonAuthorityStatus", "contractAuthorityStatus")
_SAFETY_RATING = "safetyRating"
_SAFETY_RATING_DATE = "safetyRatingDate"
_BIPD_ON_FILE = "bipdInsuranceOnFile"  # thousands of USD (unit unconfirmed)
_BIPD_REQUIRED = "bipdRequiredAmount"  # thousands of USD (unit unconfirmed)
_EMAIL = ("emailAddress", "email")
_DOCKET = "docketNumber"  # with prefix "MC" in authority records
_DOCKET_PREFIX = "prefix"

_AUTHORITY_CODES = {"A": "active", "I": "inactive", "N": "none"}
_RATINGS = {"S": "satisfactory", "C": "conditional", "U": "unsatisfactory", "N": "unrated"}
_RATINGS |= {word.upper(): word for word in _RATINGS.values()} | {"NONE": "unrated"}
_AUTHORITY_CODES |= {word.upper(): word for word in _AUTHORITY_CODES.values()}


_NOT_JSON = object()


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return _NOT_JSON


def _content(body: Any) -> Any:
    if isinstance(body, dict) and "content" in body:
        return body["content"]
    return body


def _records(content: Any, wrapper: str) -> list[dict[str, Any]]:
    """The items of `content` (one object or a list), unwrapped from {wrapper: {...}}."""
    items = content if isinstance(content, list) else [content]
    records = []
    for item in items:
        if isinstance(item, dict):
            inner = item.get(wrapper)
            records.append(inner if isinstance(inner, dict) else item)
    return records


def _value(record: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = record.get(name)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _text(record: dict[str, Any], *names: str) -> str | None:
    value = _value(record, *names)
    return " ".join(str(value).split()) if value is not None else None


def _yes(value: Any) -> bool | None:
    flag = str(value).strip().upper() if value is not None else ""
    if flag in ("Y", "YES", "TRUE"):
        return True
    if flag in ("N", "NO", "FALSE"):
        return False
    return None


def _date(value: Any) -> date | None:
    """MM/DD/YYYY (documented); ISO dates are accepted too."""
    if value is None:
        return None
    text = str(value).strip()
    for fmt, size in (("%m/%d/%Y", 10), ("%Y-%m-%d", 10)):
        try:
            return datetime.strptime(text[:size], fmt).date()
        except ValueError:
            continue
    return None


def _thousands_usd(value: Any) -> int | None:
    try:
        return round(float(str(value).replace(",", "").replace("$", "")) * 1000)
    except (TypeError, ValueError):
        return None


def digits(number: str | int | None) -> str:
    """'MC-9900001' → '9900001'."""
    return re.sub(r"\D", "", str(number)) if number is not None else ""


def _authority(records: Iterable[dict[str, Any]]) -> str | None:
    seen = []
    for record in records:
        for name in _AUTHORITY_STATUS:
            code = _text(record, name)
            if code:
                seen.append(_AUTHORITY_CODES.get(code.upper(), code.lower()))
    for status in ("active", "inactive", "none"):
        if status in seen:
            return status
    return seen[0] if seen else None


def _address(carrier: dict[str, Any]) -> Address | None:
    city, state = _text(carrier, "phyCity"), _text(carrier, "phyState")
    if not (city and state):
        return None
    try:
        return Address(
            line1=_text(carrier, "phyStreet"),
            city=city,
            state=state,
            postal_code=_text(carrier, *_ZIP),
            country=_text(carrier, "phyCountry") or "US",
        )
    except ValidationError:
        return None


def build_profile(
    carrier: dict[str, Any],
    authority: list[dict[str, Any]],
    oos: list[dict[str, Any]],
    *,
    mc: str = "",
    dot: str = "",
) -> CarrierProfile:
    """A profile from the carrier record and the authority and out-of-service records."""
    if not mc:
        mc = digits(_value(carrier, "mcNumber"))
    if not mc:
        mc = next(
            (
                digits(_value(r, _DOCKET))
                for r in authority
                if str(_value(r, _DOCKET_PREFIX) or "").upper() == "MC" and _value(r, _DOCKET)
            ),
            "",
        )
    status = _authority([*authority, carrier])
    oos_flags = [_yes(_value(r, "outOfService")) for r in [carrier, *oos]]
    # The docs: "if allowToOperate = Y, outOfServiceDate does not have value", so a date on
    # the carrier record means an order. Records of the /oos endpoint count only when
    # flagged: their shape is undocumented and they may list lifted orders.
    carrier_date = _date(_value(carrier, *_OOS_DATE))
    flagged = [r for r in oos if _yes(_value(r, "outOfService"))]
    flagged_dates = (_date(_value(r, *_OOS_DATE)) for r in flagged)
    oos_date = carrier_date or next(filter(None, flagged_dates), None)
    out_of_service: bool | None = None
    if True in oos_flags or carrier_date:
        out_of_service = True
    elif False in oos_flags:
        out_of_service = False
    rating_code = _text(carrier, _SAFETY_RATING)
    rating = _RATINGS.get(rating_code.upper(), rating_code.lower()) if rating_code else None
    bipd_on_file = _thousands_usd(_value(carrier, _BIPD_ON_FILE))
    return CarrierProfile(
        provider=FmcsaVetting.provider,
        mc_number=mc or None,
        dot_number=digits(_value(carrier, "dotNumber")) or dot or None,
        legal_name=_text(carrier, "legalName"),
        dba_name=_text(carrier, "dbaName"),
        allowed_to_operate=_yes(_value(carrier, *_ALLOWED)),
        authority_active=None if status is None else status == "active",
        authority_status=status,
        out_of_service=out_of_service,
        out_of_service_date=oos_date,
        safety_rating=rating,
        safety_rating_date=_date(_value(carrier, _SAFETY_RATING_DATE)),
        insurance_on_file=bool(bipd_on_file),  # absent: elements "only appear if they have value"
        bipd_on_file_usd=bipd_on_file,
        bipd_required_usd=_thousands_usd(_value(carrier, _BIPD_REQUIRED)),
        physical_address=_address(carrier),
        phone=_text(carrier, "telephone"),
        email=_text(carrier, *_EMAIL),
    )


# --- rules -----------------------------------------------------------------------------

_FREE_MAIL = frozenset(
    {"gmail.com", "googlemail.com", "yahoo.com", "ymail.com", "outlook.com", "hotmail.com",
     "live.com", "msn.com", "aol.com", "icloud.com", "me.com", "proton.me", "protonmail.com",
     "gmx.com", "mail.com"}
)  # fmt: skip


def _domain(email: str) -> str:
    return email.strip().lower().rpartition("@")[2]


def _email_warning(contact: str, on_file: str) -> str | None:
    """Why `contact` does not look like the carrier's address on file, or None."""
    theirs, ours = _domain(contact), _domain(on_file)
    same_org = theirs == ours or theirs.endswith("." + ours) or ours.endswith("." + theirs)
    if not same_org:
        return f"contact email domain {theirs} differs from {ours} on file with FMCSA"
    if ours in _FREE_MAIL and contact.strip().lower() != on_file.strip().lower():
        return f"contact email differs from the {ours} address on file with FMCSA"
    return None


def _usd(amount: int) -> str:
    return f"${amount:,}"


def assess(
    profile: CarrierProfile,
    *,
    min_authority_days: int = 90,
    contact_email: str | None = None,
    today: date | None = None,
) -> tuple[VettingVerdict, list[str]]:
    """The verdict and its reasons, failures first. What FMCSA must state (allowed to
    operate, active authority, insurance) fails when it is missing."""
    fails: list[str] = []
    warns: list[str] = []
    if profile.allowed_to_operate is not True:
        fails.append(
            "FMCSA does not allow the carrier to operate"
            if profile.allowed_to_operate is False
            else "FMCSA does not say the carrier is allowed to operate"
        )
    if profile.authority_active is not True:
        status = profile.authority_status
        fails.append(
            f"no active operating authority (FMCSA: {status})"
            if status
            else "FMCSA shows no operating authority"
        )
    if profile.out_of_service:
        since = profile.out_of_service_date
        fails.append(
            f"out-of-service order since {since:%m/%d/%Y}" if since else "out-of-service order"
        )
    rating = (profile.safety_rating or "").lower()
    if rating == "unsatisfactory":
        fails.append("safety rating is Unsatisfactory")
    elif rating == "conditional":
        warns.append("safety rating is Conditional")
    on_file, required = profile.bipd_on_file_usd, profile.bipd_required_usd
    if not profile.insurance_on_file:
        fails.append("no liability (BIPD) insurance on file with FMCSA")
    elif on_file is not None and required and on_file < required:
        fails.append(
            f"liability (BIPD) insurance on file {_usd(on_file)} is below the required "
            f"{_usd(required)}"
        )
    if profile.authority_granted_on:
        age = ((today or datetime.now(UTC).date()) - profile.authority_granted_on).days
        if age < min_authority_days:
            warns.append(f"authority granted {age} days ago (less than {min_authority_days})")
    if contact_email and profile.email:
        warning = _email_warning(contact_email, profile.email)
        if warning:
            warns.append(warning)
    if fails:
        return VettingVerdict.FAIL, fails + warns
    return (VettingVerdict.WARN if warns else VettingVerdict.PASS), warns


# --- the adapter -------------------------------------------------------------------------


@register(Port.VETTING, "fmcsa")
class FmcsaVetting:
    provider: ClassVar[str] = "fmcsa"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CARRIER_LOOKUP, Capability.CARRIER_VET}
    )

    def __init__(
        self,
        *,
        tenant_id: str,
        webkey_env: str = "FMCSA_WEBKEY",
        base_url: str = BASE_URL,
        min_authority_days: int = 90,
        timeout: float = 20.0,
        retry_delays: Iterable[float] = (1.0, 2.0, 4.0),
        transport: httpx.AsyncBaseTransport | None = None,  # tests
    ) -> None:
        self.tenant_id = tenant_id
        self.webkey_env = webkey_env
        self.base_url = base_url.rstrip("/") + "/"
        self.min_authority_days = min_authority_days
        self.retry_delays = tuple(retry_delays)
        self.client = httpx.AsyncClient(
            timeout=timeout, transport=transport, headers={"Accept": "application/json"}
        )

    # --- port ------------------------------------------------------------------------

    async def lookup(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> CarrierProfile:
        """By MC number when one is given (resolved to its DOT number), else by DOT."""
        mc, dot = digits(mc_number), digits(dot_number)
        if not (mc or dot):
            raise ValueError("an MC or DOT number with digits is needed")
        if mc:
            dot = await self._dot_for_mc(mc)
        carriers = _records(_content(await self._get(f"carriers/{dot}")), _CARRIER_WRAPPER)
        carrier = next((c for c in carriers if _value(c, "dotNumber", "legalName")), None)
        if carrier is None:
            raise NotFoundError(f"FMCSA has no carrier with DOT {dot}")
        authority = _records(
            _content(await self._get(f"carriers/{dot}/authority", missing_ok=True)),
            _AUTHORITY_WRAPPER,
        )
        oos = _records(
            _content(await self._get(f"carriers/{dot}/oos", missing_ok=True)), _OOS_WRAPPER
        )
        return build_profile(carrier, authority, oos, mc=mc, dot=dot)

    async def vet(
        self,
        *,
        mc_number: str | None = None,
        dot_number: str | None = None,
        contact_email: str | None = None,
    ) -> VettingReport:
        profile = await self.lookup(mc_number=mc_number, dot_number=dot_number)
        verdict, reasons = assess(
            profile, min_authority_days=self.min_authority_days, contact_email=contact_email
        )
        claimed_dot = digits(dot_number)
        if mc_number and claimed_dot and profile.dot_number and claimed_dot != profile.dot_number:
            verdict = VettingVerdict.FAIL
            reasons.insert(
                0, f"MC {profile.mc_number} belongs to DOT {profile.dot_number}, not {claimed_dot}"
            )
        return VettingReport(
            mc_number=profile.mc_number,
            dot_number=profile.dot_number,
            legal_name=profile.legal_name,
            verdict=verdict,
            reasons=reasons,
            provider=self.provider,
        )

    # --- QCMobile --------------------------------------------------------------------

    async def _dot_for_mc(self, mc: str) -> str:
        body = await self._get(f"carriers/docket-number/{mc}", missing_ok=True)
        for record in _records(_content(body), _CARRIER_WRAPPER):
            if dot := digits(_value(record, "dotNumber")):
                return dot
        raise NotFoundError(f"FMCSA has no carrier with MC {mc}")

    def _webkey(self) -> str:
        key = os.environ.get(self.webkey_env, "").strip()
        if not key:
            raise AuthenticationError(
                f"environment variable {self.webkey_env} is not set (FMCSA QCMobile web key)"
            )
        return key

    async def _get(self, path: str, *, missing_ok: bool = False) -> Any:
        """The JSON answer for `path`; None for 404 when `missing_ok`. Errors name the
        path only: the URL carries the key."""
        key = self._webkey()
        delays = iter(self.retry_delays)
        while True:
            response, problem = await self._send(path, key)
            retry_after = None
            if response is not None:
                status = response.status_code
                if status < 400:
                    body = _json(response)
                    if body is _NOT_JSON:
                        raise PortError(f"FMCSA {path}: the answer is not JSON")
                    return body
                if status == 404:
                    if missing_ok:
                        return None
                    raise NotFoundError(f"FMCSA {path}: not found")
                if status == 401:
                    raise AuthenticationError(
                        f"FMCSA refused the web key in {self.webkey_env} (HTTP 401)"
                    )
                if status == 403:
                    raise AuthenticationError(
                        f"FMCSA refused the request (HTTP 403): the web key in "
                        f"{self.webkey_env} lacks access, or FMCSA blocks this network"
                    )
                if status != 429 and status < 500:
                    detail = mask(" ".join(response.text.split())[:200], key)
                    raise PortError(f"FMCSA {path}: HTTP {status} {detail}".rstrip())
                problem = f"HTTP {status}"
                retry_after = response.headers.get("retry-after")
            delay = next(delays, None)
            if delay is None:
                raise ProviderUnavailableError(f"FMCSA {path}: {problem}")
            if retry_after and retry_after.isdigit():
                delay = min(float(retry_after), 60.0)
            log.warning("FMCSA %s: %s; retrying in %.0fs", path, problem, delay)
            await asyncio.sleep(delay)

    async def _send(self, path: str, key: str) -> tuple[httpx.Response | None, str]:
        """The response, or None and what went wrong on the way. httpx's exception holds
        the URL, so only its masked text leaves here, and errors are raised outside the
        `except` block so that it is not their __context__ either."""
        try:
            return await self.client.get(self.base_url + path, params={"webKey": key}), ""
        except httpx.HTTPError as exc:
            problem = mask(f"{type(exc).__name__}: {exc}", key)
            retryable = isinstance(exc, httpx.TransportError)
        if not retryable:
            raise PortError(f"FMCSA {path}: {problem}")
        return None, problem

    async def aclose(self) -> None:
        await self.client.aclose()
