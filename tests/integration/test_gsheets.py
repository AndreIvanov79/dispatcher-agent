"""Google Sheets adapter behaviour beyond the storage contract: the sheet is shared
with people, so their columns, cells and hand-typed rows must survive."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dispatch.adapters.storage.gsheets import GoogleSheetsLoadRepository, a1
from dispatch.domain import Address, Direction, Facility, Load, LoadRefs, Stop, StopType
from dispatch.ports.base import (
    AuthenticationError,
    ConflictError,
    NotFoundError,
    ProviderUnavailableError,
)
from dispatch.ports.storage import LoadQuery
from tests.sheets_fake import FakeAPIError, FakeWorksheet

TENANT = "t"


def repo(sheet: FakeWorksheet, **options: object) -> GoogleSheetsLoadRepository:
    return GoogleSheetsLoadRepository(
        tenant_id=TENANT,
        sheet=sheet,
        retry_delays=(0, 0),
        **options,  # type: ignore[arg-type]
    )


def load(shipment_id: str = "S1", tenant_id: str = TENANT) -> Load:
    return Load(
        tenant_id=tenant_id,
        direction=Direction.BROKERED,
        refs=LoadRefs(shipment_id=shipment_id),
        stops=[
            Stop(
                seq=1,
                type=StopType.PICKUP,
                facility=Facility(address=Address(city="Boston", state="MA", postal_code="02780")),
            )
        ],
    )


@pytest.mark.parametrize(
    ("row", "col", "ref"),
    [(1, 1, "A1"), (1, 26, "Z1"), (3, 27, "AA3"), (1, 702, "ZZ1"), (1, 703, "AAA1")],
)
def test_a1_notation(row: int, col: int, ref: str) -> None:
    assert a1(row, col) == ref


async def test_an_empty_sheet_gets_a_header_and_raw_values() -> None:
    sheet = FakeWorksheet()
    stored = await repo(sheet).upsert(load())
    header = sheet.get_all_values()[0]
    assert header[:3] == ["Shipment ID", "Carrier", "Response Required By"]
    assert header[-4:] == ["load_id", "version", "updated_at", "data"]
    assert sheet.column("Origin ZIP") == ["02780"]  # RAW: Sheets keeps the leading zero
    assert sheet.column("load_id") == [stored.id]
    writes = [kw for name, kw in sheet.calls if name in {"update", "append_row"}]
    assert {kw["value_input_option"] for kw in writes} == {"RAW"}


async def test_people_keep_their_columns_order_and_rows() -> None:
    sheet = FakeWorksheet(
        [
            ["Notes", "Status", "Shipment ID"],
            ["call the broker back", "", "typed by hand"],
        ]
    )
    r = repo(sheet, layout="dispatcher_board")
    stored = await r.upsert(load("S1"))
    rows = sheet.get_all_values()
    assert rows[0][:3] == ["Notes", "Status", "Shipment ID"]  # their order, their column
    assert rows[1][:3] == ["call the broker back", "", "typed by hand"]
    assert [x.id for x in await r.find(LoadQuery())] == [stored.id]  # hand rows are not loads

    # a dispatcher writes a note on the load's row; the next system write keeps it
    sheet.cells[2][0] = "driver confirmed"
    await r.upsert(stored.model_copy(update={"commodity": "Paper"}), expected_version=1)
    assert sheet.column("Notes") == ["call the broker back", "driver confirmed"]
    assert sheet.column("Shipment ID") == ["typed by hand", "S1"]
    assert sheet.column("version") == ["", "2"]


async def test_rows_of_other_tenants_are_invisible() -> None:
    sheet = FakeWorksheet()
    other = GoogleSheetsLoadRepository(tenant_id="other", sheet=sheet)
    await other.upsert(load("X", tenant_id="other"))
    mine = await repo(sheet).upsert(load("S1"))
    assert [x.id for x in await repo(sheet).find(LoadQuery())] == [mine.id]


async def test_rate_limits_are_retried() -> None:
    sheet = FakeWorksheet()
    sheet.fail = [FakeAPIError(429), FakeAPIError(503)]
    await repo(sheet).upsert(load())
    assert len(sheet.column("load_id")) == 1


async def test_a_sheet_that_stays_down_is_reported_as_unavailable() -> None:
    sheet = FakeWorksheet()
    sheet.fail = [FakeAPIError(503)] * 3
    with pytest.raises(ProviderUnavailableError, match="3 attempts"):
        await repo(sheet).find(LoadQuery())


async def test_client_errors_are_not_retried() -> None:
    sheet = FakeWorksheet()
    sheet.fail = [FakeAPIError(403)]
    with pytest.raises(FakeAPIError):
        await repo(sheet).find(LoadQuery())
    assert len(sheet.calls) == 1


async def test_a_broken_data_cell_is_a_conflict_not_a_silent_skip() -> None:
    sheet = FakeWorksheet()
    r = repo(sheet)
    stored = await r.upsert(load())
    sheet.cells[1][sheet.cells[0].index("data")] = '{"edited": "by hand"}'
    with pytest.raises(ConflictError, match="row 2"):
        await r.get(stored.id)


def test_configuration_errors() -> None:
    with pytest.raises(ValueError, match="spreadsheet_id"):
        GoogleSheetsLoadRepository(tenant_id=TENANT)


async def test_missing_credentials_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISPATCH_TEST_CREDS", raising=False)
    r = GoogleSheetsLoadRepository(
        "sheet-id", tenant_id=TENANT, credentials_env="DISPATCH_TEST_CREDS"
    )
    with pytest.raises(ValueError, match="DISPATCH_TEST_CREDS"):
        await r.find(LoadQuery())


def refusing_google(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: dict[str, Any]) -> None:
    import gspread

    key = tmp_path / "key.json"
    account = "dispatch@demo-project.iam.gserviceaccount.com"
    key.write_text(json.dumps({"project_id": "demo-project", "client_email": account}))
    monkeypatch.setenv("DISPATCH_TEST_CREDS", str(key))
    response = SimpleNamespace(status_code=403, json=lambda: {"error": error})

    class Refused(Exception):
        def __init__(self) -> None:
            super().__init__("403")
            self.response = response

    def refuse(_: str) -> None:
        raise PermissionError from Refused()

    client = SimpleNamespace(open_by_key=refuse)
    monkeypatch.setattr(gspread, "service_account", lambda **_: client)


def sheets(**options: Any) -> GoogleSheetsLoadRepository:
    return GoogleSheetsLoadRepository(
        "sheet-id", tenant_id=TENANT, credentials_env="DISPATCH_TEST_CREDS", **options
    )


async def test_a_disabled_api_says_where_to_enable_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    refusing_google(monkeypatch, tmp_path, {
        "message": "Google Sheets API has not been used in project 123 before or it is disabled.",
        "details": [{"reason": "SERVICE_DISABLED"}],
    })  # fmt: skip
    with pytest.raises(AuthenticationError, match=r"sheets.googleapis.com\?project=demo-project"):
        await sheets().find(LoadQuery())


async def test_an_unshared_sheet_names_the_account_to_share_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    refusing_google(monkeypatch, tmp_path, {"message": "The caller does not have permission"})
    with pytest.raises(AuthenticationError, match="share it with dispatch@demo-project"):
        await sheets().find(LoadQuery())


async def test_a_missing_sheet_names_every_likely_cause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import gspread

    refusing_google(monkeypatch, tmp_path, {})

    def missing(_: str) -> None:
        raise gspread.exceptions.SpreadsheetNotFound

    monkeypatch.setattr(
        gspread, "service_account", lambda **_: SimpleNamespace(open_by_key=missing)
    )
    with pytest.raises(NotFoundError, match=r"deleted, the id is wrong.*shared with dispatch@demo"):
        await sheets().find(LoadQuery())
