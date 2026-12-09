"""PostgreSQL storage for production installs.

storage:
  provider: postgres
  options: {url_env: DISPATCH_STORAGE_URL}   # postgresql://user:pass@host:5432/db in .env
"""

from __future__ import annotations

from typing import ClassVar

from dispatch.adapters.storage.sql import SqlLoadRepository
from dispatch.infra.sql import resolve_url
from dispatch.ports.base import Port
from dispatch.registry import register


@register(Port.STORAGE, "postgres")
class PostgresLoadRepository(SqlLoadRepository):
    provider: ClassVar[str] = "postgres"

    def __init__(
        self, url: str | None = None, *, url_env: str | None = None, tenant_id: str
    ) -> None:
        super().__init__(resolve_url(url, url_env), tenant_id=tenant_id)
