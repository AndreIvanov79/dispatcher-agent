"""Contract every primary-storage adapter must pass.

New backends (Excel, Airtable, ...) are added to the `repository` fixture
parameters; the tests themselves do not change. Google Sheets runs against an
in-memory worksheet here and against a real sheet in `tests/live`.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete

from dispatch.adapters.storage.sql import carriers, loads
from dispatch.config import ProviderConfig
from dispatch.domain import (
    Carrier,
    Direction,
    Load,
    LoadRefs,
    LoadStatus,
    SourceRef,
    VettingReport,
    VettingVerdict,
    transition,
)
from dispatch.ports.base import Capability, ConflictError, NotFoundError, Port
from dispatch.ports.storage import CarrierRepository, LoadQuery, LoadRepository
from dispatch.registry import create_adapter
from tests.sheets_fake import FakeWorksheet

TENANT = "contract"


POSTGRES_URL = os.environ.get("DISPATCH_TEST_POSTGRES_URL")


@pytest.fixture(
    params=[
        "memory",
        "sqlite",
        "gsheets",
        pytest.param(
            "postgres",
            marks=[
                pytest.mark.postgres,
                pytest.mark.skipif(not POSTGRES_URL, reason="DISPATCH_TEST_POSTGRES_URL not set"),
            ],
        ),
    ]
)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[LoadRepository]:
    options: dict[str, Any] = {}
    if request.param == "sqlite":
        options = {"path": str(tmp_path / "loads.sqlite")}
    elif request.param == "postgres":
        options = {"url": POSTGRES_URL}
    elif request.param == "gsheets":
        options = {"sheet": FakeWorksheet(), "retry_delays": ()}
    repo = create_adapter(
        Port.STORAGE, ProviderConfig(provider=request.param, options=options), tenant_id=TENANT
    )
    if request.param == "postgres":  # a shared database: start from an empty tenant
        with repo.engine.begin() as conn:
            conn.execute(delete(loads).where(loads.c.tenant_id == TENANT))
            conn.execute(delete(carriers).where(carriers.c.tenant_id == TENANT))
    yield repo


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


async def test_find_recent_loads(repository: LoadRepository) -> None:
    now = datetime.now(UTC)
    old = _load("OLD").model_copy(update={"created_at": now - timedelta(days=100)})
    # another zone, same moment: compared as a moment, not as text
    recent = _load("NEW").model_copy(
        update={"created_at": (now - timedelta(days=2)).astimezone(timezone(timedelta(hours=-5)))}
    )
    await repository.upsert(old)
    await repository.upsert(recent)
    found = await repository.find(LoadQuery(created_after=now - timedelta(days=90)))
    assert [x.refs.shipment_id for x in found] == ["NEW"]
    edge = await repository.find(LoadQuery(created_after=recent.created_at))
    assert [x.refs.shipment_id for x in edge] == ["NEW"]


async def test_returned_objects_are_copies(repository: LoadRepository) -> None:
    stored = await repository.upsert(_load())
    stored.refs.po_numbers.append("mutated")
    assert (await repository.get(stored.id)).refs.po_numbers == []


async def test_concurrent_writers_of_one_version_cannot_both_win(
    repository: LoadRepository,
) -> None:
    first = await repository.upsert(_load())
    attempts = [transition(first, LoadStatus.PARSED), transition(first, LoadStatus.CANCELLED)]
    results = await asyncio.gather(
        *(repository.upsert(a, expected_version=1) for a in attempts), return_exceptions=True
    )
    assert sorted(type(r).__name__ for r in results) == ["ConflictError", "Load"]
    winner = next(r for r in results if isinstance(r, Load))
    assert (await repository.get(first.id)).status is winner.status


async def test_tenants_are_isolated(repository: LoadRepository, tmp_path: Path) -> None:
    stored = await repository.upsert(_load())
    with pytest.raises(ValueError, match="tenant"):
        await repository.upsert(stored.model_copy(update={"tenant_id": "someone-else"}))


async def test_carriers_are_kept_where_the_backend_can(repository: LoadRepository) -> None:
    if Capability.CARRIERS not in repository.capabilities:
        pytest.skip(f"{repository.provider} does not keep carriers (vetting is not reused)")
    assert isinstance(repository, CarrierRepository)
    report = VettingReport(mc_number="123456", verdict=VettingVerdict.PASS, provider="mock")
    carrier = Carrier(tenant_id=TENANT, name="Swift Haul LLC", mc_number="123456",
                      dot_number="7654321", last_vetting=report)  # fmt: skip
    await repository.upsert_carrier(carrier)
    assert await repository.find_carrier(mc_number="123456") == carrier
    assert await repository.find_carrier(dot_number="7654321") == carrier
    assert await repository.find_carrier(mc_number="999999", dot_number="7654321") == carrier
    assert await repository.find_carrier(mc_number="999999") is None
    assert await repository.find_carrier() is None
    renamed = carrier.model_copy(update={"name": "Swift Haul Inc", "email": "ops@swift.example"})
    await repository.upsert_carrier(renamed)
    assert await repository.find_carrier(mc_number="123456") == renamed
