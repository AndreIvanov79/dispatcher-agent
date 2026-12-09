"""An in-memory stand-in for `gspread.Worksheet`, with the semantics the adapter relies on."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any


class FakeAPIError(Exception):
    """Shaped like `gspread.exceptions.APIError`: carries `response.status_code`."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


def _cell(a1: str) -> tuple[int, int]:
    match = re.fullmatch(r"([A-Z]+)(\d+)", a1)
    assert match, a1
    col = 0
    for ch in match.group(1):
        col = col * 26 + ord(ch) - 64
    return int(match.group(2)), col


class FakeWorksheet:
    def __init__(self, rows: list[list[str]] | None = None) -> None:
        self.cells: list[list[str]] = [list(r) for r in rows or []]
        self.fail: list[Exception] = []  # raised by the next calls, in order
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _next(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))
        if self.fail:
            raise self.fail.pop(0)

    def get_all_values(self) -> list[list[str]]:
        """Like gspread: up to the last non-empty row, padded to a rectangle."""
        self._next("get_all_values")
        rows = [list(r) for r in self.cells]
        while rows and not any(rows[-1]):
            rows.pop()
        width = max((len(r) for r in rows), default=0)
        return [r + [""] * (width - len(r)) for r in rows]

    def update(self, values: list[list[str]], range_name: str, *, value_input_option: str) -> None:
        self._next("update", range_name=range_name, value_input_option=value_input_option)
        row, col = _cell(range_name.split(":")[0])
        for r, line in enumerate(values, start=row):
            while len(self.cells) < r:
                self.cells.append([])
            target = self.cells[r - 1]
            for c, value in enumerate(line, start=col):
                target.extend([""] * (c - len(target)))
                target[c - 1] = value

    def append_row(self, values: list[str], *, value_input_option: str, table_range: str) -> None:
        """The Sheets append API: the row after the table that starts at `table_range`."""
        self._next("append_row", value_input_option=value_input_option, table_range=table_range)
        last = max((i for i, r in enumerate(self.cells, start=1) if any(r)), default=0)
        while len(self.cells) <= last:
            self.cells.append([])
        self.cells[last] = list(values)

    def column(self, header: str) -> list[str]:
        rows = self.get_all_values()
        i = rows[0].index(header)
        return [r[i] for r in rows[1:]]
