"""SQLite storage: a single-file database for development, demos and small installs.

Loads are stored as JSON documents with indexed columns for lookups, plus a
`version` column for optimistic locking. Uses the stdlib driver in a worker
thread, so it needs no extra dependencies.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

from dispatch.domain import Load
from dispatch.domain.models import utcnow
from dispatch.ports.base import Capability, ConflictError, NotFoundError, Port
from dispatch.ports.storage import LoadQuery
from dispatch.registry import register

_SCHEMA = """
CREATE TABLE IF NOT EXISTS loads (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL,
    shipment_id TEXT,
    source_message_id TEXT,
    assigned_dispatcher TEXT,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS loads_tenant_status ON loads (tenant_id, status);
CREATE INDEX IF NOT EXISTS loads_tenant_message ON loads (tenant_id, source_message_id);
CREATE INDEX IF NOT EXISTS loads_tenant_shipment ON loads (tenant_id, shipment_id);
"""


@register(Port.STORAGE, "sqlite")
class SqliteLoadRepository:
    provider: ClassVar[str] = "sqlite"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.LOADS_READ, Capability.LOADS_WRITE}
    )

    def __init__(self, path: str = "data/dispatch.sqlite", *, tenant_id: str, **_: Any) -> None:
        self.path = Path(path)
        self.tenant_id = tenant_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    async def get(self, load_id: str) -> Load:
        return await asyncio.to_thread(self._get, load_id)

    def _get(self, load_id: str) -> Load:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM loads WHERE id = ? AND tenant_id = ?", (load_id, self.tenant_id)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"load {load_id} not found")
        return Load.model_validate_json(row["data"])

    async def upsert(self, load: Load, *, expected_version: int | None = None) -> Load:
        return await asyncio.to_thread(self._upsert, load, expected_version)

    def _upsert(self, load: Load, expected_version: int | None) -> Load:
        if load.tenant_id != self.tenant_id:
            raise ValueError(f"load belongs to tenant {load.tenant_id!r}, not {self.tenant_id!r}")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT version FROM loads WHERE id = ?", (load.id,)).fetchone()
            current_version = row["version"] if row else 0
            if expected_version is not None and expected_version != current_version:
                raise ConflictError(
                    f"load {load.id}: expected version {expected_version}, stored {current_version}"
                )
            stored = load.model_copy(
                update={"version": current_version + 1, "updated_at": utcnow()}
            )
            conn.execute(
                """
                INSERT INTO loads (id, tenant_id, status, shipment_id, source_message_id,
                                   assigned_dispatcher, version, created_at, updated_at, data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    shipment_id = excluded.shipment_id,
                    source_message_id = excluded.source_message_id,
                    assigned_dispatcher = excluded.assigned_dispatcher,
                    version = excluded.version,
                    updated_at = excluded.updated_at,
                    data = excluded.data
                """,
                (
                    stored.id,
                    stored.tenant_id,
                    stored.status.value,
                    stored.refs.shipment_id,
                    stored.source.message_id if stored.source else None,
                    stored.assigned_dispatcher,
                    stored.version,
                    stored.created_at.isoformat(),
                    stored.updated_at.isoformat(),
                    stored.model_dump_json(),
                ),
            )
            conn.execute("COMMIT")
            return stored
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    async def find(self, query: LoadQuery) -> list[Load]:
        return await asyncio.to_thread(self._find, query)

    def _find(self, query: LoadQuery) -> list[Load]:
        clauses, params = ["tenant_id = ?"], [self.tenant_id]
        if query.statuses:
            clauses.append(f"status IN ({','.join('?' * len(query.statuses))})")
            params += [s.value for s in query.statuses]
        for column, value in (
            ("shipment_id", query.shipment_id),
            ("source_message_id", query.source_message_id),
            ("assigned_dispatcher", query.assigned_dispatcher),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        sql = f"SELECT data FROM loads WHERE {' AND '.join(clauses)} ORDER BY created_at LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(sql, (*params, query.limit)).fetchall()
        return [Load.model_validate_json(r["data"]) for r in rows]

    def __repr__(self) -> str:
        return f"SqliteLoadRepository(path={str(self.path)!r}, tenant_id={self.tenant_id!r})"
