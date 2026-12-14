from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import Carrier, Load
from dispatch.domain.models import utcnow
from dispatch.ports.base import Capability, ConflictError, NotFoundError, Port
from dispatch.ports.fleet import Fleet, FleetKind, FleetRecord, fleet_from, fleet_key
from dispatch.ports.storage import LoadQuery
from dispatch.registry import register


@register(Port.STORAGE, "memory")
class InMemoryLoadRepository(CallRecorder):
    """Process-local storage. Implements optimistic locking like the real backends."""

    provider: ClassVar[str] = "memory"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.LOADS_READ, Capability.LOADS_WRITE, Capability.CARRIERS}
    )

    def __init__(self, *, tenant_id: str | None = None, **options: Any) -> None:
        super().__init__(**options)
        self.tenant_id = tenant_id
        self._loads: dict[str, Load] = {}
        self._carriers: dict[str, Carrier] = {}
        self._fleet: dict[tuple[FleetKind, str], FleetRecord] = {}

    async def get(self, load_id: str) -> Load:
        self._record("get", load_id=load_id)
        try:
            return self._loads[load_id].model_copy(deep=True)
        except KeyError:
            raise NotFoundError(f"load {load_id} not found") from None

    async def upsert(self, load: Load, *, expected_version: int | None = None) -> Load:
        self._record("upsert", load_id=load.id, expected_version=expected_version)
        if self.tenant_id is not None and load.tenant_id != self.tenant_id:
            raise ValueError(f"load belongs to tenant {load.tenant_id!r}, not {self.tenant_id!r}")
        current = self._loads.get(load.id)
        current_version = current.version if current else 0
        if expected_version is not None and expected_version != current_version:
            raise ConflictError(
                f"load {load.id}: expected version {expected_version}, stored {current_version}"
            )
        stored = load.model_copy(
            deep=True, update={"version": current_version + 1, "updated_at": utcnow()}
        )
        self._loads[load.id] = stored
        return stored.model_copy(deep=True)

    async def find(self, query: LoadQuery) -> list[Load]:
        self._record("find", query=query.model_dump())
        result = []
        for load in self._loads.values():
            if query.statuses and load.status not in query.statuses:
                continue
            if query.shipment_id and load.refs.shipment_id != query.shipment_id:
                continue
            if query.source_message_id and (
                load.source is None or load.source.message_id != query.source_message_id
            ):
                continue
            if query.assigned_dispatcher and load.assigned_dispatcher != query.assigned_dispatcher:
                continue
            if query.created_after and load.created_at < query.created_after:
                continue
            result.append(load.model_copy(deep=True))
        result.sort(key=lambda ld: ld.created_at)
        return result[: query.limit]

    # --- carriers ----------------------------------------------------------------------

    async def upsert_carrier(self, carrier: Carrier) -> Carrier:
        self._record("upsert_carrier", carrier_id=carrier.id)
        self._carriers[carrier.id] = carrier.model_copy(deep=True)
        return carrier.model_copy(deep=True)

    async def find_carrier(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> Carrier | None:
        self._record("find_carrier", mc_number=mc_number, dot_number=dot_number)
        mine = [c for c in self._carriers.values() if self.tenant_id in (None, c.tenant_id)]
        for field, number in (("mc_number", mc_number), ("dot_number", dot_number)):
            if number and (found := next((c for c in mine if getattr(c, field) == number), None)):
                return found.model_copy(deep=True)
        return None

    # --- the fleet (DISPATCH_FLEET_SOURCE=storage) ----------------------------------------

    async def fleet(self) -> Fleet:
        self._record("fleet")
        return fleet_from(r.model_copy(deep=True) for r in self._fleet.values())

    async def save_fleet_record(self, record: FleetRecord) -> FleetRecord:
        kind, key = fleet_key(record)
        self._record("save_fleet_record", kind=kind, record_id=record.id)
        if self.tenant_id is not None and record.tenant_id != self.tenant_id:
            raise ValueError(f"{kind} belongs to tenant {record.tenant_id!r}")
        for (other_kind, other_id), other in self._fleet.items():
            if other_kind == kind and other_id != record.id and fleet_key(other)[1] == key:
                raise ConflictError(f"{kind} {key} is in the fleet already ({other_id})")
        self._fleet[(kind, record.id)] = record.model_copy(deep=True)
        return record.model_copy(deep=True)

    async def remove_fleet_record(self, kind: FleetKind, record_id: str) -> bool:
        self._record("remove_fleet_record", kind=kind, record_id=record_id)
        return self._fleet.pop((kind, record_id), None) is not None
