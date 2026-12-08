"""Idempotency store for external actions.

Key = thread id + tool call id. A resumed or retried run that reaches the same
tool call again gets the recorded result instead of repeating the side effect
(a second email, a duplicate posting). Phase 0: in-memory; phase 1 adds the
durable implementation in the system database.
"""

from __future__ import annotations

from typing import Protocol


class IdempotencyStore(Protocol):
    def get(self, key: str) -> str | None: ...

    def put(self, key: str, result: str) -> None: ...


class MemoryIdempotencyStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, result: str) -> None:
        self._data[key] = result
