"""Contract every primary-storage adapter must pass.

New backends (Postgres, Google Sheets, Excel, Airtable, ...) are added to the
`repository` fixture parameters; the tests themselves do not change.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from dispatch.config import ProviderConfig
from dispatch.domain import Direction, Load, LoadRefs, LoadStatus, SourceRef, transition
from dispatch.ports.base import ConflictError, NotFoundError, Port
from dispatch.ports.storage import LoadQuery, LoadRepository
from dispatch.registry import create_adapter

TENANT = "contract"


@pytest.fixture(params=["memory", "sqlite"])
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[LoadRepository]:
    options = {"path": str(tmp_path / "loads.sqlite")} if request.param == "sqlite" else {}
    yield create_adapter(
        Port.STORAGE, ProviderConfig(provider=request.param, options=options), tenant_id=TENANT
    )


def _load(shipment_id: str = "S1", message_id: str | None = None) -> Load:
    return Load(
        tenant_id=TENANT,
        direction=Direction.BROKERED,
        refs=LoadRefs(shipment_id=shipment_id),
        source=SourceRef(channel="email", message_id=message_id) if message_id else None,
    )


async def test_upsert_then_get_roundtrip(repository: LoadRepository) -> None:
    stored = await repository.upsert(_load())
    assert stored.version == 1
    fetched = await repository.get(stored.id)
    assert fetched == stored


async def test_get_missing_raises(repository: LoadRepository) -> None:
    with pytest.raises(NotFoundError):
        await repository.get("ld_missing")


async def test_versions_increment_and_conflicts_are_detected(repository: LoadRepository) -> None:
    first = await repository.upsert(_load())
    second = await repository.upsert(transition(first, LoadStatus.PARSED), expected_version=1)
    assert second.version == 2
    with pytest.raises(ConflictError):
        # a writer that read version 1 must not overwrite version 2
        await repository.upsert(transition(first, LoadStatus.CANCELLED), expected_version=1)
    assert (await repository.get(first.id)).status is LoadStatus.PARSED


async def test_find_filters(repository: LoadRepository) -> None:
    a = await repository.upsert(_load("A", "<a@x>"))
    await repository.upsert(transition(_load("B", "<b@x>"), LoadStatus.PARSED))
    assert [x.id for x in await repository.find(LoadQuery(source_message_id="<a@x>"))] == [a.id]
    assert [x.refs.shipment_id for x in await repository.find(LoadQuery(shipment_id="B"))] == ["B"]
    parsed = await repository.find(LoadQuery(statuses=[LoadStatus.PARSED]))
    assert [x.refs.shipment_id for x in parsed] == ["B"]
    assert len(await repository.find(LoadQuery(limit=1))) == 1


async def test_returned_objects_are_copies(repository: LoadRepository) -> None:
    stored = await repository.upsert(_load())
    stored.refs.po_numbers.append("mutated")
    assert (await repository.get(stored.id)).refs.po_numbers == []
