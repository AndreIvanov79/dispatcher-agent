"""A fake FMCSA QCMobile API behind httpx.MockTransport.

Carrier records use the element names on FMCSA's apiElements page (allowToOperate,
outOfService, outOfServiceDate, dotNumber, legalName, phyStreet...). The `content`
wrapper, the per-item wrappers and the authority, rating, insurance and email names are
not on the docs pages; they are the adapter's assumptions, marked there as unconfirmed.

Carriers are invented. DOT numbers start at 99,000,001 and MC numbers at 9,900,001,
above any number FMCSA has issued.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

WEBKEY = "Test+Web/Key=="  # characters that must be URL-encoded in a query
DOT = "99000001"
MC = "9900001"


def carrier_record(dot: str = DOT, **fields: Any) -> dict[str, Any]:
    """A carrier in good standing. A field set to None is left out, as QCMobile leaves
    out elements without a value."""
    record: dict[str, Any] = {
        # documented
        "dotNumber": int(dot),
        "legalName": "Example Test Carrier LLC",
        "dbaName": "Example Test",
        "allowToOperate": "Y",
        "outOfService": "N",
        "phyStreet": "100 Example Rd",
        "phyCity": "SPRINGFIELD",
        "phyState": "IL",
        "phyZip": "62701",
        "phyCountry": "US",
        "telephone": "(555) 010-0142",
        # unconfirmed
        "commonAuthorityStatus": "A",
        "contractAuthorityStatus": "N",
        "brokerAuthorityStatus": "N",
        "safetyRating": "S",
        "safetyRatingDate": "05/14/2019",
        "bipdInsuranceRequired": "Y",
        "bipdInsuranceOnFile": "1000",
        "bipdRequiredAmount": "750",
        "emailAddress": "dispatch@example-test-carrier.example",
    }
    record.update(fields)
    return {k: v for k, v in record.items() if v is not None}


def authority_record(dot: str = DOT, mc: str = MC, **fields: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "dotNumber": int(dot),
        "docketNumber": int(mc),
        "prefix": "MC",
        "commonAuthorityStatus": "A",
        "contractAuthorityStatus": "N",
        "brokerAuthorityStatus": "N",
        "authorizedForProperty": "Y",
        "authorizedForBroker": "N",
    }
    record.update(fields)
    return {k: v for k, v in record.items() if v is not None}


class FakeQCMobile:
    def __init__(self) -> None:
        self.carriers: dict[str, dict[str, Any]] = {}  # DOT → carrier record
        self.dockets: dict[str, str] = {}  # MC → DOT
        self.authority: dict[str, list[dict[str, Any]]] = {}  # DOT → authority records
        self.oos: dict[str, list[dict[str, Any]]] = {}  # DOT → out-of-service records
        self.fail: list[httpx.Response | Exception] = []  # answers for the next requests
        self.requests: list[httpx.Request] = []
        self.unknown_dot_status = 404  # or 200 with "content": null
        self.unknown_mc_status = 200  # with "content": [] (or 404)

    def add(self, dot: str = DOT, mc: str | None = MC, **fields: Any) -> dict[str, Any]:
        record = carrier_record(dot, **fields)
        self.carriers[dot] = record
        if mc:
            self.dockets[mc] = dot
            self.authority[dot] = [authority_record(dot, mc)]
        return record

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def paths(self) -> list[str]:
        return [r.url.path.removeprefix("/qc/services/") for r in self.requests]

    # --- HTTP ------------------------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.params.get("webKey") != WEBKEY:
            return httpx.Response(401, text="Unauthorized")
        if self.fail:
            answer = self.fail.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        path = request.url.path.removeprefix("/qc/services/").rstrip("/")
        if m := re.fullmatch(r"carriers/docket-number/(\d+)", path):
            dot = self.dockets.get(m.group(1))
            if dot is None:
                if self.unknown_mc_status == 404:
                    return httpx.Response(404, text="Not Found")
                return _ok([])
            return _ok([_wrap("carrier", self.carriers[dot])])
        if m := re.fullmatch(r"carriers/(\d+)(?:/(authority|oos))?", path):
            dot, part = m.groups()
            if dot not in self.carriers:
                if part is None and self.unknown_dot_status == 200:
                    return _ok(None)
                return httpx.Response(404, text="Not Found")
            if part == "authority":
                return _ok([_wrap("carrierAuthority", r) for r in self.authority.get(dot, [])])
            if part == "oos":
                return _ok([_wrap("oos", r) for r in self.oos.get(dot, [])])
            return _ok(_wrap("carrier", self.carriers[dot]))
        return httpx.Response(404, text="Unknown Resource")


def _wrap(name: str, record: dict[str, Any]) -> dict[str, Any]:
    return {"_links": {"self": {"href": "https://qcmobile.example/..."}}, name: record}


def _ok(content: Any) -> httpx.Response:
    return httpx.Response(200, json={"content": content, "retrievalDate": "2026-12-10T12:00:00"})
