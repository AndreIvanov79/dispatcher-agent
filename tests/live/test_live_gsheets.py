"""Google Sheets against a real spreadsheet. Free (Sheets API quota only).

Needs GOOGLE_APPLICATION_CREDENTIALS (service-account key) and DISPATCH_TEST_SHEET_ID
(a sheet shared with that account as Editor). A temporary tab is created and removed.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from dotenv import load_dotenv

from dispatch.adapters.storage.gsheets import SCOPES, GoogleSheetsLoadRepository, not_found, refused
from dispatch.domain import Direction, Load, LoadRefs, LoadStatus, transition
from dispatch.ports.base import ConflictError
from dispatch.ports.storage import LoadQuery

pytestmark = pytest.mark.live
load_dotenv(override=False)

SHEET_ID = os.environ.get("DISPATCH_TEST_SHEET_ID")
CREDS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")


@pytest.fixture
def repository() -> Iterator[GoogleSheetsLoadRepository]:
    if not (SHEET_ID and CREDS):
        pytest.skip("DISPATCH_TEST_SHEET_ID and GOOGLE_APPLICATION_CREDENTIALS not set")
    import gspread

    try:
        spreadsheet = gspread.service_account(filename=CREDS, scopes=SCOPES).open_by_key(SHEET_ID)
    except PermissionError as exc:
        pytest.fail(refused(exc.__cause__ or exc, CREDS), pytrace=False)
    except gspread.exceptions.SpreadsheetNotFound:
        pytest.fail(not_found("DISPATCH_TEST_SHEET_ID", CREDS), pytrace=False)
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
