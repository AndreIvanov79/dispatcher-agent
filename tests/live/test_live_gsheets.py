"""Google Sheets against a real spreadsheet. Free (Sheets API quota only).

Needs GOOGLE_APPLICATION_CREDENTIALS (service-account key) and DISPATCH_TEST_SHEET_ID
(a sheet shared with that account as Editor). Temporary tabs are created and removed; the
fleet written to one is the tests' made-up fleet.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from dotenv import load_dotenv

from dispatch.adapters.storage.gsheets import SCOPES, GoogleSheetsLoadRepository, not_found, refused
from dispatch.domain import Direction, Load, LoadRefs, LoadStatus, transition
from dispatch.fleet import ConfigFleet, import_fleet
from dispatch.ports.base import ConflictError
from dispatch.ports.storage import LoadQuery
from tests.conftest import FLEET, make_config

pytestmark = pytest.mark.live
load_dotenv(override=False)

SHEET_ID = os.environ.get("DISPATCH_TEST_SHEET_ID")
CREDS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")


@pytest.fixture
def spreadsheet() -> Any:
    if not (SHEET_ID and CREDS):
        pytest.skip("DISPATCH_TEST_SHEET_ID and GOOGLE_APPLICATION_CREDENTIALS not set")
    import gspread

    try:
        return gspread.service_account(filename=CREDS, scopes=SCOPES).open_by_key(SHEET_ID)
    except PermissionError as exc:
        pytest.fail(refused(exc.__cause__ or exc, CREDS), pytrace=False)
    except gspread.exceptions.SpreadsheetNotFound:
        pytest.fail(not_found("DISPATCH_TEST_SHEET_ID", CREDS), pytrace=False)


@pytest.fixture
def repository(spreadsheet: Any) -> Iterator[GoogleSheetsLoadRepository]:
    tab = spreadsheet.add_worksheet(f"dispatch-test-{uuid.uuid4().hex[:6]}", rows=20, cols=30)
    try:
        yield GoogleSheetsLoadRepository(SHEET_ID, tenant_id="live", worksheet=tab.title)
    finally:
        spreadsheet.del_worksheet(tab)


async def test_roundtrip_versions_and_find(repository: GoogleSheetsLoadRepository) -> None:
    new = Load(tenant_id="live", direction=Direction.BROKERED, refs=LoadRefs(shipment_id="0042"))
    stored = await repository.upsert(new)
    assert await repository.get(stored.id) == stored
    parsed = await repository.upsert(transition(stored, LoadStatus.PARSED), expected_version=1)
    with pytest.raises(ConflictError):
        await repository.upsert(transition(stored, LoadStatus.CANCELLED), expected_version=1)
    found = await repository.find(LoadQuery(shipment_id="0042"))
    assert [x.id for x in found] == [parsed.id]
    assert repository.sheet.get_all_values()[1][0] == "0042"  # RAW keeps leading zeros


async def test_the_fleet_tab_is_made_and_reads_back(spreadsheet: Any) -> None:
    import gspread

    name = f"dispatch-fleet-test-{uuid.uuid4().hex[:6]}"
    repository = GoogleSheetsLoadRepository(SHEET_ID, tenant_id="live", fleet_worksheet=name)
    config = make_config(tenant_id="live", fleet=FLEET)
    try:
        assert (await repository.fleet()).trucks == []  # no tab yet, and none made
        await import_fleet(config, repository)
        fleet = await repository.fleet()
        assert fleet.problems == []
        assert fleet.model_dump() == (await ConfigFleet(config).fleet()).model_dump()
        units = spreadsheet.worksheet(name).col_values(1)
        assert units == ["Unit", "101", "102", "201"]
    finally:
        with contextlib.suppress(gspread.exceptions.WorksheetNotFound):
            spreadsheet.del_worksheet(spreadsheet.worksheet(name))
