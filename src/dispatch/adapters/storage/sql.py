"""SQL storage for loads: SQLite or Postgres through SQLAlchemy Core.

A load is stored as a JSON document plus indexed columns for lookups and a
`version` column for optimistic locking. The update is guarded by the version it
read, so two writers cannot both win, whatever the isolation level.

Registered as `sqlite` (option `path`) and `postgres` (option `url` or `url_env`).
"""

from __future__ import annotations

import asyncio
from datetime import UTC
from typing import Any, ClassVar

from sqlalchemy import (
    Column,
    Engine,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError

from dispatch.domain import Carrier, Driver, Load, Truck
from dispatch.domain.models import utcnow
from dispatch.infra.sql import make_engine, write_transaction
from dispatch.ports.base import Capability, ConflictError, NotFoundError
from dispatch.ports.fleet import Fleet, FleetKind, FleetRecord, fleet_from, fleet_key
from dispatch.ports.storage import LoadQuery

metadata = MetaData()

# Same layout as the phase 0 SQLite adapter, so existing files keep working.
loads = Table(
    "loads",
    metadata,
    Column("id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("status", String, nullable=False),
    Column("shipment_id", String),
    Column("source_message_id", String),
    Column("assigned_dispatcher", String),
    Column("version", Integer, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("data", Text, nullable=False),
    Index("loads_tenant_status", "tenant_id", "status"),
    Index("loads_tenant_message", "tenant_id", "source_message_id"),
    Index("loads_tenant_shipment", "tenant_id", "shipment_id"),
)
carriers = Table(  # carriers we dealt with; the vetting is reused while fresh
    "carriers",
    metadata,
    Column("id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("mc_number", String),
    Column("dot_number", String),
    Column("updated_at", String, nullable=False),
    Column("data", Text, nullable=False),
    Index("carriers_tenant_mc", "tenant_id", "mc_number"),
    Index("carriers_tenant_dot", "tenant_id", "dot_number"),
)
# The trucks we dispatch (DISPATCH_FLEET_SOURCE=storage): our client carriers, their
# trucks and drivers, one JSON document each. `key` is what must not repeat in a tenant's
# fleet: a unit number (case ignored), an MC number.
fleet = Table(
    "fleet",
    metadata,
    Column("tenant_id", String, primary_key=True),
    Column("kind", String, primary_key=True),  # carrier | truck | driver
    Column("id", String, primary_key=True),
    Column("key", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("data", Text, nullable=False),
    UniqueConstraint("tenant_id", "kind", "key", name="fleet_tenant_kind_key"),
)
FLEET_MODELS: dict[str, type[Carrier] | type[Truck] | type[Driver]] = {
    "carrier": Carrier,
    "truck": Truck,
    "driver": Driver,
}


class SqlLoadRepository:
    provider: ClassVar[str] = "sql"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.LOADS_READ, Capability.LOADS_WRITE, Capability.CARRIERS}
    )

    def __init__(self, url: str, *, tenant_id: str, engine: Engine | None = None) -> None:
        self.tenant_id = tenant_id
        self.engine = engine or make_engine(url)
        metadata.create_all(self.engine)

    # --- port ------------------------------------------------------------------------

    async def get(self, load_id: str) -> Load:
        return await asyncio.to_thread(self._get, load_id)

    async def upsert(self, load: Load, *, expected_version: int | None = None) -> Load:
        return await asyncio.to_thread(self._upsert, load, expected_version)

    async def find(self, query: LoadQuery) -> list[Load]:
        return await asyncio.to_thread(self._find, query)

    async def upsert_carrier(self, carrier: Carrier) -> Carrier:
        return await asyncio.to_thread(self._upsert_carrier, carrier)

    async def find_carrier(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> Carrier | None:
        return await asyncio.to_thread(self._find_carrier, mc_number, dot_number)

    async def fleet(self) -> Fleet:
        return await asyncio.to_thread(self._fleet)

    async def save_fleet_record(self, record: FleetRecord) -> FleetRecord:
        return await asyncio.to_thread(self._save_fleet_record, record)

    async def remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        return await asyncio.to_thread(self._remove_fleet_record, kind, record_id)

    # --- implementation --------------------------------------------------------------

    def _get(self, load_id: str) -> Load:
        stmt = select(loads.c.data).where(
            loads.c.id == load_id, loads.c.tenant_id == self.tenant_id
        )
        with self.engine.connect() as conn:
            data = conn.execute(stmt).scalar_one_or_none()
        if data is None:
            raise NotFoundError(f"load {load_id} not found")
        return Load.model_validate_json(data)

    def _upsert(self, load: Load, expected_version: int | None) -> Load:
        if load.tenant_id != self.tenant_id:
            raise ValueError(f"load belongs to tenant {load.tenant_id!r}, not {self.tenant_id!r}")
        with write_transaction(self.engine) as conn:
            current = conn.execute(
                select(loads.c.version, loads.c.tenant_id)
                .where(loads.c.id == load.id)
                .with_for_update()
            ).one_or_none()
            if current is not None and current.tenant_id != self.tenant_id:
                raise ConflictError(f"load id {load.id} is taken by another tenant")
            current_version = current.version if current else 0
            if expected_version is not None and expected_version != current_version:
                raise ConflictError(
                    f"load {load.id}: expected version {expected_version}, stored {current_version}"
                )
            stored = load.model_copy(
                update={"version": current_version + 1, "updated_at": utcnow()}
            )
            row = self._row(stored)
            if current is None:
                try:
                    conn.execute(insert(loads).values(**row))
                except IntegrityError as exc:  # inserted concurrently
                    raise ConflictError(f"load {load.id} was created concurrently") from exc
            else:
                result = conn.execute(
                    update(loads)
                    .where(loads.c.id == load.id, loads.c.version == current_version)
                    .values(**row)
                )
                if result.rowcount != 1:
                    raise ConflictError(f"load {load.id} changed while it was being saved")
        return stored

    def _find(self, query: LoadQuery) -> list[Load]:
        stmt = select(loads.c.data).where(loads.c.tenant_id == self.tenant_id)
        if query.statuses:
            stmt = stmt.where(loads.c.status.in_([s.value for s in query.statuses]))
        if query.shipment_id is not None:
            stmt = stmt.where(loads.c.shipment_id == query.shipment_id)
        if query.source_message_id is not None:
            stmt = stmt.where(loads.c.source_message_id == query.source_message_id)
        if query.assigned_dispatcher is not None:
            stmt = stmt.where(loads.c.assigned_dispatcher == query.assigned_dispatcher)
        if query.created_after is not None:  # stored as ISO text in UTC: compares as text
            stmt = stmt.where(loads.c.created_at >= query.created_after.astimezone(UTC).isoformat())
        stmt = stmt.order_by(loads.c.created_at, loads.c.id).limit(query.limit)
        with self.engine.connect() as conn:
            return [Load.model_validate_json(d) for d in conn.execute(stmt).scalars()]

    def _upsert_carrier(self, carrier: Carrier) -> Carrier:
        if carrier.tenant_id != self.tenant_id:
            raise ValueError(f"carrier belongs to tenant {carrier.tenant_id!r}")
        row = {"tenant_id": self.tenant_id, "mc_number": carrier.mc_number,
               "dot_number": carrier.dot_number, "updated_at": utcnow().isoformat(),
               "data": carrier.model_dump_json()}  # fmt: skip
        with write_transaction(self.engine) as conn:
            changed = conn.execute(
                update(carriers)
                .where(carriers.c.id == carrier.id, carriers.c.tenant_id == self.tenant_id)
                .values(**row)
            ).rowcount
            if not changed:
                conn.execute(insert(carriers).values(id=carrier.id, **row))
        return carrier

    def _find_carrier(self, mc_number: str | None, dot_number: str | None) -> Carrier | None:
        with self.engine.connect() as conn:
            for column, number in ((carriers.c.mc_number, mc_number),
                                   (carriers.c.dot_number, dot_number)):  # fmt: skip
                if not number:
                    continue
                data = conn.execute(
                    select(carriers.c.data)
                    .where(carriers.c.tenant_id == self.tenant_id, column == number)
                    .order_by(carriers.c.updated_at.desc())
                    .limit(1)
                ).scalar_one_or_none()
                if data is not None:
                    return Carrier.model_validate_json(data)
        return None

    def _fleet(self) -> Fleet:
        stmt = select(fleet.c.kind, fleet.c.data).where(fleet.c.tenant_id == self.tenant_id)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return fleet_from(FLEET_MODELS[kind].model_validate_json(data) for kind, data in rows)

    def _save_fleet_record(self, record: FleetRecord) -> FleetRecord:
        kind, key = fleet_key(record)
        if record.tenant_id != self.tenant_id:
            raise ValueError(f"{kind} belongs to tenant {record.tenant_id!r}")
        mine = (fleet.c.tenant_id == self.tenant_id, fleet.c.kind == kind)
        row = {"key": key, "updated_at": utcnow().isoformat(), "data": record.model_dump_json()}
        try:
            with write_transaction(self.engine) as conn:
                taken = conn.execute(
                    select(fleet.c.id).where(*mine, fleet.c.key == key, fleet.c.id != record.id)
                ).scalar_one_or_none()
                if taken is not None:
                    raise ConflictError(f"{kind} {key} is in the fleet already ({taken})")
                changed = conn.execute(
                    update(fleet).where(*mine, fleet.c.id == record.id).values(**row)
                ).rowcount
                if not changed:
                    new = {"tenant_id": self.tenant_id, "kind": kind, "id": record.id, **row}
                    conn.execute(insert(fleet).values(**new))
        except IntegrityError as exc:  # the same unit or MC saved concurrently
            raise ConflictError(f"{kind} {key} is in the fleet already") from exc
        return record

    def _remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        with write_transaction(self.engine) as conn:
            mine = (fleet.c.tenant_id == self.tenant_id, fleet.c.kind == kind)
            removed = conn.execute(delete(fleet).where(*mine, fleet.c.id == record_id)).rowcount
        return bool(removed)

    @staticmethod
    def _row(load: Load) -> dict[str, Any]:
        return {
            "id": load.id,
            "tenant_id": load.tenant_id,
            "status": load.status.value,
            "shipment_id": load.refs.shipment_id,
            "source_message_id": load.source.message_id if load.source else None,
            "assigned_dispatcher": load.assigned_dispatcher,
            "version": load.version,
            "created_at": load.created_at.astimezone(UTC).isoformat(),
            "updated_at": load.updated_at.isoformat(),
            "data": load.model_dump_json(),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(url={self.engine.url!r}, tenant_id={self.tenant_id!r})"
