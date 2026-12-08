from __future__ import annotations

from typing import Any


class CallRecorder:
    """Mixin that records adapter calls for assertions in tests."""

    def __init__(self, **_options: Any) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _record(self, method: str, **kwargs: Any) -> None:
        self.calls.append((method, kwargs))

    def count(self, method: str) -> int:
        return sum(1 for name, _ in self.calls if name == method)
