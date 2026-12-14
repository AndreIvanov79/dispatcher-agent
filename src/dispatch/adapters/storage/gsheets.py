"""Google Sheets as the primary business database.

    storage:
      provider: gsheets
      options:
        spreadsheet_id_env: DISPATCH_SHEET_ID      # or spreadsheet_id: "1AbC..."
        worksheet: Loads                           # default: the first tab
        layout: tender_full                        # or dispatcher_board, or `columns: [...]`
        credentials_env: GOOGLE_APPLICATION_CREDENTIALS   # path to a service-account JSON
        fleet_worksheet: Fleet                     # the fleet's tab (DISPATCH_FLEET_SOURCE=storage)

Share the spreadsheet with the service account's email. Only the `spreadsheets`
scope is requested.

Each load is one row: the visible columns of the layout plus system columns
(`load_id`, `version`, `updated_at`, `data`); see `sheets_layout`. Columns are found
by header, so people may reorder them and add their own; their cells are kept.

With DISPATCH_FLEET_SOURCE=storage the fleet is the "Fleet" tab of the same spreadsheet,
made on the first save (`dispatch-spike fleet import`): a row per truck with its client
carrier and driver, which people may edit; see `sheets_fleet`.

Sheets has no transactions: the version check narrows the race between two writers
but cannot close it. Writes in one process are serialized; run one worker per sheet.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar, Protocol, TypeVar

from pydantic import ValidationError

from dispatch.adapters.storage.sheets_fleet import HEADERS as FLEET_HEADERS
from dispatch.adapters.storage.sheets_fleet import FleetGrid, read_fleet
from dispatch.adapters.storage.sheets_layout import SYSTEM_COLUMNS, Layout, layout_from
from dispatch.domain import Load
from dispatch.domain.models import utcnow
from dispatch.ports.base import (
    AuthenticationError,
    Capability,
    ConflictError,
    NotFoundError,
    Port,
    ProviderUnavailableError,
)
from dispatch.ports.fleet import Fleet, FleetKind, FleetRecord, fleet_key
from dispatch.ports.storage import LoadQuery
from dispatch.registry import register

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
RETRY_STATUSES = {429, 500, 502, 503, 504}
T = TypeVar("T")


class Worksheet(Protocol):
    """The part of `gspread.Worksheet` this adapter uses: `get_all_values()`,
    `update(values=, range_name=, value_input_option=)` and
    `append_row(values, value_input_option=, table_range=)`."""

    def get_all_values(self, *args: Any, **kwargs: Any) -> list[list[Any]]: ...

    def update(self, *args: Any, **kwargs: Any) -> Any: ...

    def append_row(self, *args: Any, **kwargs: Any) -> Any: ...


def a1(row: int, col: int) -> str:
    """1-based row/column → A1 notation."""
    letters = ""
    while col:
        col, rem = divmod(col - 1, 26)
        letters = chr(65 + rem) + letters
    return f"{letters}{row}"


@register(Port.STORAGE, "gsheets")
class GoogleSheetsLoadRepository:
    provider: ClassVar[str] = "gsheets"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.LOADS_READ, Capability.LOADS_WRITE}
    )

    def __init__(
        self,
        spreadsheet_id: str | None = None,
        *,
        tenant_id: str,
        spreadsheet_id_env: str | None = None,
        worksheet: str | None = None,
        layout: str | None = None,
        columns: list[dict[str, str]] | None = None,
        credentials_env: str = "GOOGLE_APPLICATION_CREDENTIALS",
        value_input: str = "RAW",  # RAW keeps ZIPs like 02780 and ids as text
        fleet_worksheet: str = "Fleet",
        sheet: Worksheet | None = None,  # an open worksheet (tests)
        fleet_sheet: Worksheet | None = None,  # an open fleet tab (tests)
        retry_delays: tuple[float, ...] = (1.0, 2.0, 4.0),
    ) -> None:
        self.tenant_id = tenant_id
        self.layout: Layout = layout_from(layout, columns)
        self.spreadsheet_id = spreadsheet_id or (
            os.environ.get(spreadsheet_id_env) if spreadsheet_id_env else None
        )
        if sheet is None and not self.spreadsheet_id:
            raise ValueError("gsheets: set spreadsheet_id or spreadsheet_id_env")
        self.worksheet_name = worksheet
        if worksheet is not None and worksheet == fleet_worksheet:
            raise ValueError(f"gsheets: the loads and the fleet need tabs of their own, not "
                             f"both {worksheet!r}")  # fmt: skip
        self.fleet_worksheet = fleet_worksheet
        self.credentials_env = credentials_env
        self.value_input = value_input.upper()
        self.retry_delays = retry_delays
        self._sheet = sheet
        self._fleet_sheet = fleet_sheet
        self._book: Any = None  # the gspread Spreadsheet, once opened
        self._lock = threading.Lock()

    # --- port ------------------------------------------------------------------------

    async def get(self, load_id: str) -> Load:
        return await asyncio.to_thread(self._locked, self._get, load_id)

    async def upsert(self, load: Load, *, expected_version: int | None = None) -> Load:
        return await asyncio.to_thread(self._locked, self._upsert, load, expected_version)

    async def find(self, query: LoadQuery) -> list[Load]:
        return await asyncio.to_thread(self._locked, self._find, query)

    # --- the fleet (DISPATCH_FLEET_SOURCE=storage) ----------------------------------------

    async def fleet(self) -> Fleet:
        return await asyncio.to_thread(self._locked, self._fleet)

    async def save_fleet_record(self, record: FleetRecord) -> FleetRecord:
        return await asyncio.to_thread(self._locked, self._save_fleet_record, record)

    async def remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        return await asyncio.to_thread(self._locked, self._remove_fleet_record, kind, record_id)

    def _fleet(self) -> Fleet:
        tab = self._fleet_tab(create=False)
        if tab is None:
            return Fleet()
        fleet = read_fleet(self._values(tab), self.tenant_id).fleet()
        problems = [f"{self.fleet_worksheet} tab, {p}" for p in fleet.problems]
        return fleet.model_copy(update={"problems": problems})

    def _save_fleet_record(self, record: FleetRecord) -> FleetRecord:
        kind = fleet_key(record)[0]
        if record.tenant_id != self.tenant_id:
            raise ValueError(f"{kind} belongs to tenant {record.tenant_id!r}")
        self._change_fleet(lambda grid: grid.save(record))
        return record

    def _remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        return self._change_fleet(lambda grid: grid.remove(kind, record_id))

    def _change_fleet(self, change: Callable[[FleetGrid], T]) -> T:
        tab = self._fleet_tab(create=True)
        assert tab is not None
        grid = FleetGrid(self._values(tab), self.tenant_id, utcnow().isoformat())
        result = change(grid)
        update, append = grid.writes()
        width = len(grid.rows[0])
        for row, cells in update:
            self._call(tab.update, values=[cells], range_name=f"{a1(row, 1)}:{a1(row, width)}",
                       value_input_option=self.value_input)  # fmt: skip
        for cells in append:
            self._call(tab.append_row, cells, value_input_option=self.value_input,
                       table_range="A1")  # fmt: skip
        return result

    # --- implementation --------------------------------------------------------------

    def _locked(self, fn: Callable[..., T], *args: Any) -> T:
        with self._lock:
            return fn(*args)

    def _get(self, load_id: str) -> Load:
        rows, cols = self._read()
        found = self._row_of(rows, cols, load_id)
        if found is None:
            raise NotFoundError(f"load {load_id} not found")
        return found[1]

    def _upsert(self, load: Load, expected_version: int | None) -> Load:
        if load.tenant_id != self.tenant_id:
            raise ValueError(f"load belongs to tenant {load.tenant_id!r}, not {self.tenant_id!r}")
        rows, cols = self._read()
        found = self._row_of(rows, cols, load.id)
        current_version = found[1].version if found else 0
        if expected_version is not None and expected_version != current_version:
            raise ConflictError(
                f"load {load.id}: expected version {expected_version}, stored {current_version}"
            )
        stored = load.model_copy(update={"version": current_version + 1, "updated_at": utcnow()})
        width = max(cols.values()) + 1
        existing = rows[found[0] - 1] if found else []
        cells = [existing[i] if i < len(existing) else "" for i in range(width)]
        for header, value in self.layout.values(stored).items():
            cells[cols[header]] = value
        if found:
            row = found[0]
            self._call(
                self.sheet.update,
                values=[cells],
                range_name=f"{a1(row, 1)}:{a1(row, width)}",
                value_input_option=self.value_input,
            )
        else:
            self._call(
                self.sheet.append_row,
                cells,
                value_input_option=self.value_input,
                table_range="A1",
            )
        return stored

    def _find(self, query: LoadQuery) -> list[Load]:
        rows, cols = self._read()
        result = []
        for load in self._loads(rows, cols):
            if query.statuses and load.status not in query.statuses:
                continue
            if query.shipment_id is not None and load.refs.shipment_id != query.shipment_id:
                continue
            if query.source_message_id is not None and (
                load.source is None or load.source.message_id != query.source_message_id
            ):
                continue
            if (
                query.assigned_dispatcher is not None
                and load.assigned_dispatcher != query.assigned_dispatcher
            ):
                continue
            if query.created_after is not None and load.created_at < query.created_after:
                continue
            result.append(load)
        result.sort(key=lambda ld: (ld.created_at, ld.id))
        return result[: query.limit]

    # --- sheet access ----------------------------------------------------------------

    @property
    def sheet(self) -> Worksheet:
        if self._sheet is None:
            self._sheet = self._open()
        return self._sheet

    def _open(self) -> Worksheet:
        import gspread

        book = self._spreadsheet()
        with self._google_errors():
            try:
                if self.worksheet_name:
                    return self._call(book.worksheet, self.worksheet_name)
                return self._call(lambda: book.sheet1)
            except gspread.exceptions.WorksheetNotFound as exc:
                raise NotFoundError(f"the spreadsheet has no tab {self.worksheet_name!r}") from exc

    def _fleet_tab(self, *, create: bool) -> Worksheet | None:
        """The fleet's tab; made when `create` and it is not there, else None."""
        if self._fleet_sheet is None:
            import gspread

            book = self._spreadsheet()
            with self._google_errors():
                try:
                    self._fleet_sheet = self._call(book.worksheet, self.fleet_worksheet)
                except gspread.exceptions.WorksheetNotFound:
                    if not create:
                        return None
                    self._fleet_sheet = self._call(
                        book.add_worksheet, title=self.fleet_worksheet, rows=100,
                        cols=max(26, len(FLEET_HEADERS)),
                    )  # fmt: skip
        return self._fleet_sheet

    def _spreadsheet(self) -> Any:
        if self._book is None:
            import gspread

            if not self.spreadsheet_id:
                raise ValueError("gsheets: set spreadsheet_id or spreadsheet_id_env")
            client = gspread.service_account(filename=self._key_path(), scopes=SCOPES)
            with self._google_errors():
                self._book = self._call(client.open_by_key, self.spreadsheet_id)
        return self._book

    def _key_path(self) -> str:
        path = os.environ.get(self.credentials_env)
        if not path:
            raise ValueError(
                f"environment variable {self.credentials_env} is not set "
                "(path to a Google service-account JSON key)"
            )
        return path

    @contextmanager
    def _google_errors(self) -> Iterator[None]:
        """Google's refusals as the port's errors, with what a person should do."""
        import gspread

        try:
            yield
        except PermissionError as exc:  # gspread's answer to a 403 on open_by_key
            raise AuthenticationError(refused(exc.__cause__ or exc, self._key_path())) from exc
        except gspread.exceptions.SpreadsheetNotFound as exc:
            raise NotFoundError(not_found(str(self.spreadsheet_id), self._key_path())) from exc
        except gspread.exceptions.APIError as exc:
            if exc.response.status_code in (401, 403):
                raise AuthenticationError(refused(exc, self._key_path())) from exc
            raise

    def _values(self, tab: Worksheet) -> list[list[str]]:
        return [[str(c) for c in r] for r in self._call(tab.get_all_values)]

    def _read(self) -> tuple[list[list[str]], dict[str, int]]:
        """All rows (1-based: rows[0] is the header) and header → column index.
        Adds missing layout and system columns to the header."""
        rows = self._values(self.sheet)
        header = list(rows[0]) if rows else []
        missing = [h for h in self.layout.headers if h not in header]
        if missing:
            header += missing
            self._call(
                self.sheet.update,
                values=[header],
                range_name=f"A1:{a1(1, len(header))}",
                value_input_option="RAW",
            )
            rows = [header, *rows[1:]] if rows else [header]
        return rows, {h: i for i, h in enumerate(header) if h}

    def _loads(self, rows: list[list[str]], cols: dict[str, int]) -> list[Load]:
        return [load for _, load in self._parsed(rows, cols)]

    def _row_of(
        self, rows: list[list[str]], cols: dict[str, int], load_id: str
    ) -> tuple[int, Load] | None:
        key = cols["load_id"]
        for number, row in enumerate(rows[1:], start=2):
            if key < len(row) and row[key] == load_id:
                load = self._load(row, cols, number)
                if load is not None:
                    return number, load
        return None

    def _parsed(self, rows: list[list[str]], cols: dict[str, int]) -> list[tuple[int, Load]]:
        result = []
        for number, row in enumerate(rows[1:], start=2):
            load = self._load(row, cols, number)
            if load is not None:
                result.append((number, load))
        return result

    def _load(self, row: list[str], cols: dict[str, int], number: int) -> Load | None:
        data_col = cols["data"]
        if data_col >= len(row) or not row[data_col].strip():
            return None  # a row people typed by hand: not managed by the system
        try:
            load = Load.model_validate_json(row[data_col])
        except ValidationError as exc:
            raise ConflictError(f"row {number}: the data column is not a valid load") from exc
        if load.tenant_id != self.tenant_id:
            return None
        return load

    def _call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Retry rate limits and server errors with backoff."""
        for attempt, delay in enumerate((*self.retry_delays, None)):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status not in RETRY_STATUSES:
                    raise
                if delay is None:
                    raise ProviderUnavailableError(
                        f"Google Sheets unavailable after {attempt + 1} attempts: {exc}"
                    ) from exc
                time.sleep(delay)
        raise AssertionError("unreachable")

    def __repr__(self) -> str:
        return (
            f"GoogleSheetsLoadRepository(spreadsheet_id={self.spreadsheet_id!r}, "
            f"worksheet={self.worksheet_name!r}, fleet_worksheet={self.fleet_worksheet!r}, "
            f"tenant_id={self.tenant_id!r})"
        )


def refused(error: BaseException, key_path: str) -> str:
    """Why Google refused the service account, and what a person should do about it."""
    response = getattr(error, "response", None)
    try:
        body = response.json().get("error", {}) if response is not None else {}
    except (ValueError, AttributeError):
        body = {}
    message = str(body.get("message") or error or "permission denied")
    reasons = {d.get("reason") for d in body.get("details", []) if isinstance(d, dict)}
    key = _key_facts(key_path)
    if "SERVICE_DISABLED" in reasons or "has not been used" in message or "disabled" in message:
        project = key.get("project_id", "")
        return (
            f"the Google Sheets API is turned off in Google Cloud project {project or '(the key)'}"
            ": enable it at https://console.cloud.google.com/apis/library/sheets.googleapis.com"
            + (f"?project={project}" if project else "")
            + " and retry in a few minutes"
        )
    who = key.get("client_email", "the service account")
    return f"Google refused access to the spreadsheet ({message}): share it with {who} as Editor"


def not_found(spreadsheet_id: str, key_path: str) -> str:
    who = _key_facts(key_path).get("client_email", "the service account")
    return (
        f"spreadsheet {spreadsheet_id} not found: it was deleted, the id is wrong (take it from"
        f" the sheet URL), or it is not shared with {who} (share it as Editor)"
    )


def _key_facts(path: str) -> dict[str, str]:
    """The project and account email from a service-account key, nothing secret."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: str(data[k]) for k in ("project_id", "client_email") if data.get(k)}


assert set(SYSTEM_COLUMNS) == {"load_id", "version", "updated_at", "data"}
