"""Technical database: message dedupe, outbox, audit, events, round-robin (SQLite and
Postgres)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dispatch.infra.mail_links import MailLink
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


def test_outbox_runs_an_action_once_and_flags_one_cut_off(db: SystemDB, tenant: str) -> None:
    store = db.idempotency_store(tenant)
    sent, cut = f"{tenant}:t:call-1", f"{tenant}:t:call-2"
    assert store.begin(sent, action="send_email", load_id="ld_1").state == "new"
    store.finish(sent, "message 42")
    again = store.begin(sent, action="send_email")
    assert (again.state, again.result) == ("done", "message 42")

    assert store.begin(cut, action="book_carrier", load_id="ld_1").state == "new"
    # the process died before finish: never run again, and people are told once
    assert store.begin(cut, action="book_carrier").state == "in_doubt"
    assert store.begin(cut, action="book_carrier").state == "in_doubt"
    flagged = db.unannounced_in_doubt(tenant)
    assert [(e.action, e.load_id) for e in flagged] == [("book_carrier", "ld_1")]
    db.mark_announced([e.key for e in flagged])
    assert db.unannounced_in_doubt(tenant) == []


def test_outbox_honours_results_recorded_before_it(db: SystemDB, tenant: str) -> None:
    legacy = db.idempotency_store(tenant)
    legacy.put(f"{tenant}:old:call", '{"content": "posted"}')
    claim = legacy.begin(f"{tenant}:old:call", action="post_load")
    assert (claim.state, claim.result) == ("done", '{"content": "posted"}')


def test_audit_log_is_durable_and_finds_the_load(db: SystemDB, tenant: str) -> None:
    audit = db.audit_log(tenant)
    audit.record("tool.executed", tool="post_load", key="acme:load:ld_7:call_1",
                 args={"load_id": "ld_7", "rate": 700})  # fmt: skip
    audit.record("action.executed", action="tender_reply", load_id="ld_7")
    audit.record("policy.decision", tool="get_load", args={"load_id": "ld_8"})
    again = SystemDB(engine=db.engine).audit_log(tenant)  # another process
    assert [e.event for e in again.entries(load_id="ld_7")] == [
        "tool.executed",
        "action.executed",
    ]
    assert again.entries(load_id="ld_7")[0].data["args"]["rate"] == 700
    assert [e.data["tool"] for e in again.events("policy.decision")] == ["get_load"]


def test_events_queue_in_order_and_dedupe(db: SystemDB, tenant: str) -> None:
    assert db.add_event(tenant, "ld_1", "offer", {"mc": "123456"}, dedupe_key="msg-1")
    assert not db.add_event(tenant, "ld_1", "offer", {"mc": "123456"}, dedupe_key="msg-1")
    assert db.add_event(tenant, "ld_2", "decide_again")
    assert db.add_event(tenant, "ld_2", "decide_again")  # no key: no dedupe
    pending = db.pending_events(tenant)
    assert [(e.load_id, e.kind) for e in pending] == [
        ("ld_1", "offer"),
        ("ld_2", "decide_again"),
        ("ld_2", "decide_again"),
    ]
    assert pending[0].payload == {"mc": "123456"}
    db.finish_event(pending[0].id, "done")
    db.finish_event(pending[1].id, "dropped", "not waiting")
    assert [e.id for e in db.pending_events(tenant)] == [pending[2].id]


def test_mail_about_a_load_finds_its_answers(db: SystemDB, tenant: str) -> None:
    db.link_mail(tenant, "<counter-1@acme>", "ld_1", "counter_offer")
    db.link_mail(tenant, "<ratecon-2@acme>", "ld_2", "rate_confirmation")
    db.link_mail(tenant, "<counter-1@acme>", "ld_9", "counter_offer")  # the first link stays
    assert db.link_of(tenant, ["<counter-1@acme>"]) == MailLink("ld_1", "counter_offer")
    # a thread: the latest of our messages in it decides
    assert (
        db.link_of(tenant, ["<counter-1@acme>", "<x@carrier>", "<ratecon-2@acme>"]).load_id
        == "ld_2"  # type: ignore[union-attr]
    )
    assert db.link_of(tenant, ["<x@carrier>"]) is None
    assert db.link_of(tenant, []) is None
    assert db.link_of("another-tenant", ["<counter-1@acme>"]) is None
