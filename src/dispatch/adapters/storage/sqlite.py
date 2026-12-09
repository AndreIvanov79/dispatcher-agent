"""SQLite storage: a single-file database for development, demos and small installs."""

from __future__ import annotations

from typing import ClassVar

from dispatch.adapters.storage.sql import SqlLoadRepository
from dispatch.ports.base import Port
from dispatch.registry import register


@register(Port.STORAGE, "sqlite")
class SqliteLoadRepository(SqlLoadRepository):
    provider: ClassVar[str] = "sqlite"

    def __init__(self, path: str = "data/dispatch.sqlite", *, tenant_id: str) -> None:
        super().__init__(path, tenant_id=tenant_id)
