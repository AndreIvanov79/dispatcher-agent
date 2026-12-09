"""Technical database: message dedupe, idempotency, round-robin (SQLite and Postgres)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dispatch.infra.system_db import SystemDB

POSTGRES_URL = os.environ.get("DISPATCH_TEST_POSTGRES_URL")


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=[
                pytest.mark.postgres,
                pytest.mark.skipif(not POSTGRES_URL, reason="DISPATCH_TEST_POSTGRES_URL not set"),
            ],
        ),
    ]
)
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SystemDB]:
    url = str(tmp_path / "system.sqlite") if request.param == "sqlite" else POSTGRES_URL
    assert url
    yield SystemDB(url)


@pytest.fixture
def tenant() -> str:
    return f"t-{uuid.uuid4().hex[:8]}"  # a fresh tenant per test: Postgres is shared


def test_a_message_is_processed_once(db: SystemDB, tenant: str) -> None:
    first = db.claim_message(tenant, "<m1@x>", provider_ref="gmail-1")
    assert first is not None and first.status == "processing" and first.attempts == 1
    db.finish_message(tenant, "<m1@x>", "done", category="load_tender", load_id="ld_1")
    assert db.claim_message(tenant, "<m1@x>") is None
    record = db.get_message(tenant, "<m1@x>")
    assert record is not None
    assert (record.status, record.category, record.load_id) == ("done", "load_tender", "ld_1")


def test_failed_or_interrupted_messages_are_retried(db: SystemDB, tenant: str) -> None:
    db.claim_message(tenant, "<m2@x>")
    db.finish_message(tenant, "<m2@x>", "failed", error="timeout")
    retry = db.claim_message(tenant, "<m2@x>")
    assert retry is not None and retry.attempts == 2
    assert db.claim_message(tenant, "<m2@x>") is None  # its worker is still on it
    again = db.claim_message(tenant, "<m2@x>", lease_seconds=0)  # that worker crashed
    assert again is not None and again.attempts == 3


def test_ignored_messages_stay_ignored_and_tenants_are_separate(db: SystemDB, tenant: str) -> None:
    db.claim_message(tenant, "<m3@x>")
    db.finish_message(tenant, "<m3@x>", "ignored", category="spam")
    assert db.claim_message(tenant, "<m3@x>") is None
    assert db.claim_message(f"{tenant}-other", "<m3@x>") is not None


def test_round_robin_is_shared_across_concurrent_workers(db: SystemDB, tenant: str) -> None:
    with ThreadPoolExecutor(max_workers=6) as pool:
        picks = list(pool.map(lambda _: db.next_in_rotation(tenant, "dispatchers", 3), range(30)))
    assert sorted(picks) == sorted([0, 1, 2] * 10)


def test_idempotency_keeps_the_first_result(db: SystemDB, tenant: str) -> None:
    store = db.idempotency_store()
    key = f"{tenant}:call_1"
    assert store.get(key) is None
    store.put(key, '{"ok": 1}')
    store.put(key, '{"ok": 2}')
    assert store.get(key) == '{"ok": 1}'


def test_concurrent_workers_claim_a_new_message_once(db: SystemDB, tenant: str) -> None:
    with ThreadPoolExecutor(max_workers=6) as pool:
        claims = list(pool.map(lambda _: db.claim_message(tenant, "<race@x>"), range(6)))
    assert sum(c is not None for c in claims) == 1


def test_an_approval_gets_one_card_even_when_raced(db: SystemDB, tenant: str) -> None:
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: db.card_for(tenant, "thr", "ap-1"), range(6)))
    assert sum(created for _, created in results) == 1
    assert len({card.token for card, _ in results}) == 1
    token = results[0][0].token
    assert db.decide_card(token, "approve", "Anna") is True
    assert db.decide_card(token, "reject", "Boris") is False  # decided once
    card = db.get_card(token)
    assert card is not None and (card.status, card.decided_by) == ("approve", "Anna")


def test_counters_can_be_set_and_read(db: SystemDB, tenant: str) -> None:
    assert db.get_counter(tenant, "offset") is None
    db.set_counter(tenant, "offset", 5)
    db.set_counter(tenant, "offset", 9)
    assert db.get_counter(tenant, "offset") == 9
