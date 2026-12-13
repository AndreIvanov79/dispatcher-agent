"""The technical database: what the system needs to run reliably, whatever the tenant
chose as its business database (a spreadsheet cannot do this).

- `inbound_messages`: every email seen, its processing status and outcome. The
  RFC Message-ID is the key, so a redelivered or re-polled email is processed once.
- `outbox`: every external action, recorded as started before it runs and as done
  (with its result) after, so a resumed run never repeats it and an action cut off in
  the middle is "in doubt" for a person to check (`infra/idempotency.py`).
- `idempotency`: plain "sent once" marks (cards, notices); before the outbox it also
  held tool results, which `outbox` still reads.
- `audit_log`: what agents and steps did and decided: policy decisions, approvals,
  every external action.
- `events`: things a load's run waits for (an offer, a reply, "decide again"), queued
  until the worker hands them to the run.
- `counters`: small atomic counters (round-robin assignment).
- `approval_cards`: approvals sent to people as chat cards. Buttons carry a short
  random token (Telegram allows 64 bytes of callback data); the row holds the thread
  and approval it answers, and records who decided, once.

Postgres in production, SQLite in development (`DISPATCH_SYSTEM_DB_URL`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel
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
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError

from dispatch.domain.models import Availability, AvailabilityStatus, utcnow
from dispatch.infra.audit import AuditEntry
from dispatch.infra.idempotency import Claim
from dispatch.infra.mail_links import MailLink
from dispatch.infra.sql import make_engine, write_transaction

log = logging.getLogger("dispatch.audit")

metadata = MetaData()

inbound_messages = Table(
    "inbound_messages",
    metadata,
    Column("tenant_id", String, primary_key=True),
    Column("message_id", String, primary_key=True),
    Column("provider_ref", String),
    Column("status", String, nullable=False),
    Column("category", String),
    Column("load_id", String),
    Column("thread_id", String),
    Column("attempts", Integer, nullable=False, default=0),
    Column("error", Text),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)

idempotency = Table(
    "idempotency",
    metadata,
    Column("key", String, primary_key=True),
    Column("result", Text, nullable=False),
    Column("created_at", String, nullable=False),
)

counters = Table(
    "counters",
    metadata,
    Column("tenant_id", String, primary_key=True),
    Column("name", String, primary_key=True),
    Column("value", Integer, nullable=False),
)

outbox = Table(
    "outbox",
    metadata,
    Column("key", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("action", String, nullable=False),
    Column("load_id", String),
    Column("status", String, nullable=False),  # pending | done | in_doubt
    Column("result", Text),
    Column("announced", Integer, nullable=False, default=0),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)

audit_log = Table(
    "audit_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String, nullable=False),
    Column("event", String, nullable=False),
    Column("thread_id", String),
    Column("load_id", String),
    Column("data", Text, nullable=False),
    Column("at", String, nullable=False),
)

mail_links = Table(  # mail we sent about a load: answers to it belong to that load
    "mail_links",
    metadata,
    Column("tenant_id", String, primary_key=True),
    Column("message_id", String, primary_key=True),
    Column("load_id", String, nullable=False),
    Column("purpose", String, nullable=False),
    Column("created_at", String, nullable=False),
)
events = Table(
    "events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String, nullable=False),
    Column("load_id", String, nullable=False),
    Column("kind", String, nullable=False),
    Column("payload", Text, nullable=False),
    Column("dedupe_key", String),
    Column("status", String, nullable=False),  # pending | done | dropped
    Column("note", Text),
    Column("created_at", String, nullable=False),
    Column("handled_at", String),
    UniqueConstraint("tenant_id", "dedupe_key", name="uq_event_dedupe"),
)

availabilities = Table(  # trucks marked free (`/free`): operational state, both fleet sources
    "availabilities",
    metadata,
    Column("id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("truck_id", String, nullable=False),
    Column("status", String, nullable=False),  # open | booked | cancelled | expired
    Column("data", Text, nullable=False),  # the Availability as JSON
    Column("extra", Text),  # what the truck's run keeps with it (shortlist, bids), JSON
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
Index(  # one open availability per truck
    "uq_open_availability",
    availabilities.c.tenant_id,
    availabilities.c.truck_id,
    unique=True,
    sqlite_where=availabilities.c.status == "open",
    postgresql_where=availabilities.c.status == "open",
)

approval_cards = Table(
    "approval_cards",
    metadata,
    Column("token", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("thread_id", String, nullable=False),
    Column("approval_id", String, nullable=False),
    Column("load_id", String),
    Column("chat_id", String),
    Column("message_id", String),
    Column("status", String, nullable=False),
    Column("decided_by", String),
    Column("created_at", String, nullable=False),
    Column("decided_at", String),
    UniqueConstraint("tenant_id", "thread_id", "approval_id", name="uq_approval_card"),
)

MessageStatus = Literal["processing", "done", "ignored", "failed"]
# A claim older than this is taken to be from a worker that crashed. Longer than any
# single run (intake, extraction and the agents up to their first approval).
DEFAULT_LEASE_SECONDS = 600.0
CardStatus = Literal["pending", "approve", "edit", "reject", "expired"]
TERMINAL: frozenset[str] = frozenset({"done", "ignored"})
EventStatus = Literal["pending", "done", "dropped"]


def _insert_for(engine: Engine) -> Any:
    """INSERT with ON CONFLICT for the engine's dialect."""
    dialect = engine.dialect.name
    if dialect == "postgresql":
        return postgresql.insert
    if dialect == "sqlite":
        return sqlite.insert
    raise NotImplementedError(f"system database on {dialect}")


class InboundRecord(BaseModel):
    tenant_id: str
    message_id: str
    provider_ref: str | None = None
    status: MessageStatus
    category: str | None = None
    load_id: str | None = None
    thread_id: str | None = None
    attempts: int = 0
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class ApprovalCard(BaseModel):
    token: str
    tenant_id: str
    thread_id: str
    approval_id: str
    load_id: str | None = None
    chat_id: str | None = None
    message_id: str | None = None
    status: CardStatus
    decided_by: str | None = None
    created_at: datetime
    decided_at: datetime | None = None


class LoadEvent(BaseModel):
    id: int
    tenant_id: str
    load_id: str
    kind: str
    payload: dict[str, Any]
    dedupe_key: str | None = None
    status: EventStatus
    note: str | None = None
    created_at: datetime
    handled_at: datetime | None = None


class OutboxEntry(BaseModel):
    key: str
    tenant_id: str
    action: str
    load_id: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime


class SystemDB:
    def __init__(self, url: str = "sqlite:///data/system.sqlite", *, engine: Engine | None = None):
        self.engine = engine or make_engine(url)
        metadata.create_all(self.engine)

    # --- inbound messages ------------------------------------------------------------

    def claim_message(
        self,
        tenant_id: str,
        message_id: str,
        *,
        provider_ref: str | None = None,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
    ) -> InboundRecord | None:
        """Start processing a message. Returns None if it was handled (done or ignored)
        or another worker is on it. A failed message is claimed again (attempts + 1), and
        so is one left `processing` longer than the lease (its worker crashed)."""
        now_dt = utcnow()
        now = now_dt.isoformat()
        key = (inbound_messages.c.tenant_id == tenant_id) & (
            inbound_messages.c.message_id == message_id
        )
        with write_transaction(self.engine) as conn:
            row = conn.execute(select(inbound_messages).where(key).with_for_update()).one_or_none()
            if row is not None and row.status in TERMINAL:
                return None
            if row is not None and row.status == "processing":
                started = datetime.fromisoformat(row.updated_at)
                if (now_dt - started).total_seconds() < lease_seconds:
                    return None  # another worker is on it
            if row is None:
                inserted = conn.execute(
                    self._upsert()(inbound_messages)
                    .values(
                        tenant_id=tenant_id,
                        message_id=message_id,
                        provider_ref=provider_ref,
                        status="processing",
                        attempts=1,
                        created_at=now,
                        updated_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=["tenant_id", "message_id"])
                    .returning(inbound_messages.c.message_id)
                ).first()
                if inserted is None:  # another worker claimed it first
                    return None
            else:
                conn.execute(
                    update(inbound_messages)
                    .where(key)
                    .values(
                        status="processing",
                        attempts=row.attempts + 1,
                        provider_ref=provider_ref or row.provider_ref,
                        updated_at=now,
                    )
                )
            stored = conn.execute(select(inbound_messages).where(key)).one()
        return InboundRecord.model_validate(stored._asdict())

    def finish_message(
        self,
        tenant_id: str,
        message_id: str,
        status: MessageStatus,
        *,
        category: str | None = None,
        load_id: str | None = None,
        thread_id: str | None = None,
        error: str | None = None,
    ) -> None:
        values = {"status": status, "updated_at": utcnow().isoformat(), "error": error}
        values |= {
            k: v
            for k, v in (("category", category), ("load_id", load_id), ("thread_id", thread_id))
            if v is not None
        }
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(inbound_messages)
                .where(
                    (inbound_messages.c.tenant_id == tenant_id)
                    & (inbound_messages.c.message_id == message_id)
                )
                .values(**values)
            )

    def get_message(self, tenant_id: str, message_id: str) -> InboundRecord | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(inbound_messages).where(
                    (inbound_messages.c.tenant_id == tenant_id)
                    & (inbound_messages.c.message_id == message_id)
                )
            ).one_or_none()
        return InboundRecord.model_validate(row._asdict()) if row else None

    def messages_by_ref(self, tenant_id: str, refs: list[str]) -> dict[str, InboundRecord]:
        """Recorded emails by their mailbox id (`provider_ref`)."""
        found: dict[str, InboundRecord] = {}
        with self.engine.connect() as conn:
            for start in range(0, len(refs), 500):  # bounded IN lists
                rows = conn.execute(
                    select(inbound_messages).where(
                        (inbound_messages.c.tenant_id == tenant_id)
                        & inbound_messages.c.provider_ref.in_(refs[start : start + 500])
                    )
                )
                for row in rows:
                    record = InboundRecord.model_validate(row._asdict())
                    found[str(row.provider_ref)] = record
        return found

    async def aclaim_message(
        self, tenant_id: str, message_id: str, *, provider_ref: str | None = None
    ) -> InboundRecord | None:
        return await asyncio.to_thread(
            self.claim_message, tenant_id, message_id, provider_ref=provider_ref
        )

    async def afinish_message(
        self, tenant_id: str, message_id: str, status: MessageStatus, **fields: str | None
    ) -> None:
        await asyncio.to_thread(self.finish_message, tenant_id, message_id, status, **fields)

    # --- counters --------------------------------------------------------------------

    def next_in_rotation(self, tenant_id: str, name: str, size: int) -> int:
        """0, 1, ..., size-1, 0, ... atomically across workers and restarts."""
        if size < 1:
            raise ValueError("rotation size must be at least 1")
        return (self._bump(tenant_id, name) - 1) % size

    def _upsert(self) -> Any:
        return _insert_for(self.engine)

    def _bump(self, tenant_id: str, name: str) -> int:
        """Increment a counter in one statement: the first worker creates it, the others
        wait on the row (a SELECT ... FOR UPDATE cannot lock a row that is not there yet)."""
        stmt = (
            self._upsert()(counters)
            .values(tenant_id=tenant_id, name=name, value=1)
            .on_conflict_do_update(
                index_elements=["tenant_id", "name"], set_={"value": counters.c.value + 1}
            )
            .returning(counters.c.value)
        )
        with write_transaction(self.engine) as conn:
            value: int = conn.execute(stmt).scalar_one()
        return value

    # --- approval cards --------------------------------------------------------------

    def card_for(
        self, tenant_id: str, thread_id: str, approval_id: str, *, load_id: str | None = None
    ) -> tuple[ApprovalCard, bool]:
        """The card for an approval, created on first call: (card, created)."""
        key = (
            (approval_cards.c.tenant_id == tenant_id)
            & (approval_cards.c.thread_id == thread_id)
            & (approval_cards.c.approval_id == approval_id)
        )
        stmt = (
            self._upsert()(approval_cards)
            .values(
                token=secrets.token_urlsafe(9),
                tenant_id=tenant_id,
                thread_id=thread_id,
                approval_id=approval_id,
                load_id=load_id,
                status="pending",
                created_at=utcnow().isoformat(),
            )
            .on_conflict_do_nothing(index_elements=["tenant_id", "thread_id", "approval_id"])
            .returning(approval_cards.c.token)
        )
        with write_transaction(self.engine) as conn:
            # no row back: another worker made it first
            created = conn.execute(stmt).first() is not None
            row = conn.execute(select(approval_cards).where(key)).one()
        return ApprovalCard.model_validate(row._asdict()), created

    def set_card_message(self, token: str, chat_id: str, message_id: str) -> None:
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(approval_cards)
                .where(approval_cards.c.token == token)
                .values(chat_id=chat_id, message_id=message_id)
            )

    def get_card(self, token: str) -> ApprovalCard | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(approval_cards).where(approval_cards.c.token == token)
            ).one_or_none()
        return ApprovalCard.model_validate(row._asdict()) if row else None

    def decide_card(self, token: str, status: CardStatus, decided_by: str) -> bool:
        """Record a decision once: False if the card was already decided."""
        with write_transaction(self.engine) as conn:
            result = conn.execute(
                update(approval_cards)
                .where((approval_cards.c.token == token) & (approval_cards.c.status == "pending"))
                .values(status=status, decided_by=decided_by, decided_at=utcnow().isoformat())
            )
        return result.rowcount == 1

    def reopen_card(self, token: str) -> None:
        """Undo a decision that could not be applied (the run rejected it)."""
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(approval_cards)
                .where(approval_cards.c.token == token)
                .values(status="pending", decided_by=None, decided_at=None)
            )

    def get_counter(self, tenant_id: str, name: str) -> int | None:
        with self.engine.connect() as conn:
            value: int | None = conn.execute(
                select(counters.c.value).where(
                    (counters.c.tenant_id == tenant_id) & (counters.c.name == name)
                )
            ).scalar_one_or_none()
        return value

    def set_counter(self, tenant_id: str, name: str, value: int) -> None:
        stmt = (
            self._upsert()(counters)
            .values(tenant_id=tenant_id, name=name, value=value)
            .on_conflict_do_update(index_elements=["tenant_id", "name"], set_={"value": value})
        )
        with write_transaction(self.engine) as conn:
            conn.execute(stmt)

    # --- outbox, audit -----------------------------------------------------------------

    def idempotency_store(self, tenant_id: str = "") -> SqlIdempotencyStore:
        return SqlIdempotencyStore(self.engine, tenant_id)

    def audit_log(self, tenant_id: str) -> SqlAuditLog:
        return SqlAuditLog(self.engine, tenant_id)

    def unannounced_in_doubt(self, tenant_id: str) -> list[OutboxEntry]:
        """Actions cut off in the middle that no person was told about yet."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(outbox)
                .where(
                    (outbox.c.tenant_id == tenant_id)
                    & (outbox.c.status == "in_doubt")
                    & (outbox.c.announced == 0)
                )
                .order_by(outbox.c.updated_at)
            )
            return [OutboxEntry.model_validate(row._asdict()) for row in rows]

    def mark_announced(self, keys: list[str]) -> None:
        if not keys:
            return
        with write_transaction(self.engine) as conn:
            conn.execute(update(outbox).where(outbox.c.key.in_(keys)).values(announced=1))

    # --- mail about loads ---------------------------------------------------------------

    def link_mail(self, tenant_id: str, message_id: str, load_id: str, purpose: str) -> None:
        """Remember that mail with this Message-ID was about this load."""
        stmt = (
            self._upsert()(mail_links)
            .values(
                tenant_id=tenant_id,
                message_id=message_id,
                load_id=load_id,
                purpose=purpose,
                created_at=utcnow().isoformat(),
            )
            .on_conflict_do_nothing(index_elements=["tenant_id", "message_id"])
        )
        with write_transaction(self.engine) as conn:
            conn.execute(stmt)

    def recent_sent_mail(self, tenant_id: str, limit: int = 40) -> list[str]:
        """Message-IDs of the latest mail we sent, newest first, up to `limit` of each
        kind: bids to brokers, and the rest (counters, acceptances, rate cons), so a busy
        day of bids does not push out the answers a booking waits for. Per mail the id
        linked last: the one it went out with, if the mailbox replaced ours."""
        links = mail_links.c
        bids = links.purpose.like("bid:%")
        latest: list[str] = []
        with self.engine.connect() as conn:
            for kind in (bids, ~bids):
                rows = conn.execute(
                    select(links.message_id, links.load_id, links.purpose)
                    .where((links.tenant_id == tenant_id) & kind)
                    .order_by(links.created_at.desc())
                    .limit(limit * 2)
                ).all()
                seen: set[tuple[str, str]] = set()
                found = []
                for row in rows:
                    if (row.load_id, row.purpose) not in seen:
                        seen.add((row.load_id, row.purpose))
                        found.append(row.message_id)
                latest += found[:limit]
        return latest

    def link_of(self, tenant_id: str, message_ids: list[str]) -> MailLink | None:
        """What an answer belongs to: the latest of its thread's Message-IDs we sent."""
        if not message_ids:
            return None
        links = mail_links.c
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(links.message_id, links.load_id, links.purpose).where(
                    (links.tenant_id == tenant_id) & links.message_id.in_(message_ids)
                )
            ).all()
        found = {row.message_id: MailLink(row.load_id, row.purpose) for row in rows}
        return next((found[m] for m in reversed(message_ids) if m in found), None)

    # --- trucks marked free ------------------------------------------------------------

    def open_availability(self, item: Availability) -> Availability | None:
        """Mark a truck free; returns the open availability it replaces (cancelled).
        Marks for one truck take turns (a lock per truck); should one slip past, the
        unique index refuses it and it tries again, replacing the other."""
        for attempt in range(3):
            try:
                return self._open_availability(item)
            except IntegrityError:
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    def _open_availability(self, item: Availability) -> Availability | None:
        now = utcnow()
        rows = availabilities.c
        with write_transaction(self.engine) as conn:
            if self.engine.dialect.name == "postgresql":  # SQLite: BEGIN IMMEDIATE did it
                key = f"availability:{item.tenant_id}:{item.truck_id}"
                conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": key})
            old = conn.execute(
                select(rows.data).where(
                    (rows.tenant_id == item.tenant_id)
                    & (rows.truck_id == item.truck_id)
                    & (rows.status == "open")
                )
            ).first()
            replaced = None
            if old is not None:
                replaced = Availability.model_validate_json(old.data).model_copy(
                    update={"status": "cancelled", "closed_at": now}
                )
                conn.execute(
                    update(availabilities)
                    .where(rows.id == replaced.id)
                    .values(
                        status="cancelled",
                        data=replaced.model_dump_json(),
                        updated_at=now.isoformat(),
                    )
                )
            conn.execute(
                insert(availabilities).values(
                    id=item.id,
                    tenant_id=item.tenant_id,
                    truck_id=item.truck_id,
                    status=item.status,
                    data=item.model_dump_json(),
                    created_at=now.isoformat(),
                    updated_at=now.isoformat(),
                )
            )
        return replaced

    def availability(self, tenant_id: str, availability_id: str) -> Availability | None:
        rows = availabilities.c
        with self.engine.connect() as conn:
            row = conn.execute(
                select(rows.data).where(
                    (rows.tenant_id == tenant_id) & (rows.id == availability_id)
                )
            ).first()
        return Availability.model_validate_json(row.data) if row else None

    def open_availabilities(self, tenant_id: str) -> list[Availability]:
        rows = availabilities.c
        with self.engine.connect() as conn:
            found = conn.execute(
                select(rows.data)
                .where((rows.tenant_id == tenant_id) & (rows.status == "open"))
                .order_by(rows.created_at)
            ).all()
        return [Availability.model_validate_json(r.data) for r in found]

    def close_availability(
        self,
        tenant_id: str,
        availability_id: str,
        status: AvailabilityStatus,
        *,
        load_id: str | None = None,
    ) -> Availability | None:
        """Close an open availability; None if it was not open (closed already)."""
        rows = availabilities.c
        now = utcnow()
        with write_transaction(self.engine) as conn:
            row = conn.execute(
                select(rows.data).where(
                    (rows.tenant_id == tenant_id)
                    & (rows.id == availability_id)
                    & (rows.status == "open")
                )
            ).first()
            if row is None:
                return None
            closed = Availability.model_validate_json(row.data).model_copy(
                update={"status": status, "closed_at": now, "load_id": load_id}
            )
            conn.execute(
                update(availabilities)
                .where((rows.id == availability_id) & (rows.status == "open"))
                .values(status=status, data=closed.model_dump_json(), updated_at=now.isoformat())
            )
        return closed

    def availability_extra(self, tenant_id: str, availability_id: str) -> dict[str, Any]:
        rows = availabilities.c
        with self.engine.connect() as conn:
            row = conn.execute(
                select(rows.extra).where(
                    (rows.tenant_id == tenant_id) & (rows.id == availability_id)
                )
            ).first()
        return json.loads(row.extra) if row and row.extra else {}

    def set_availability_extra(
        self, tenant_id: str, availability_id: str, extra: dict[str, Any]
    ) -> None:
        rows = availabilities.c
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(availabilities)
                .where((rows.tenant_id == tenant_id) & (rows.id == availability_id))
                .values(extra=json.dumps(extra, default=str), updated_at=utcnow().isoformat())
            )

    # --- events ------------------------------------------------------------------------

    def add_event(
        self,
        tenant_id: str,
        load_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        dedupe_key: str | None = None,
    ) -> bool:
        """Queue an event for a load's run; False if one with this dedupe key exists."""
        stmt = (
            self._upsert()(events)
            .values(
                tenant_id=tenant_id,
                load_id=load_id,
                kind=kind,
                payload=json.dumps(payload or {}, default=str),
                dedupe_key=dedupe_key,
                status="pending",
                created_at=utcnow().isoformat(),
            )
            .on_conflict_do_nothing(index_elements=["tenant_id", "dedupe_key"])
            .returning(events.c.id)
        )
        with write_transaction(self.engine) as conn:
            return conn.execute(stmt).first() is not None

    def pending_events(self, tenant_id: str, limit: int = 50) -> list[LoadEvent]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(events)
                .where((events.c.tenant_id == tenant_id) & (events.c.status == "pending"))
                .order_by(events.c.id)
                .limit(limit)
            )
            return [_event(row._asdict()) for row in rows]

    def finish_event(self, event_id: int, status: EventStatus, note: str | None = None) -> None:
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(events)
                .where(events.c.id == event_id)
                .values(status=status, note=note, handled_at=utcnow().isoformat())
            )


def _event(row: dict[str, Any]) -> LoadEvent:
    return LoadEvent.model_validate({**row, "payload": json.loads(row["payload"])})


class SqlAuditLog:
    """Durable `AuditSink`: one row per entry, written as it happens."""

    def __init__(self, engine: Engine, tenant_id: str) -> None:
        self.engine = engine
        self.tenant_id = tenant_id

    def record(self, event: str, **data: Any) -> None:
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        load_id = data.get("load_id") or (args or {}).get("load_id")
        thread_id = data.get("thread_id")
        if thread_id is None and isinstance(data.get("key"), str) and event.startswith("tool."):
            thread_id = data["key"].rsplit(":", 1)[0]  # thread_id:tool_call_id
        with write_transaction(self.engine) as conn:
            conn.execute(
                insert(audit_log).values(
                    tenant_id=self.tenant_id,
                    event=event,
                    thread_id=thread_id,
                    load_id=load_id,
                    data=json.dumps(data, ensure_ascii=False, default=str),
                    at=utcnow().isoformat(),
                )
            )
        log.info("%s %s", event, data)

    def entries(self, *, load_id: str | None = None) -> list[AuditEntry]:
        query = select(audit_log).where(audit_log.c.tenant_id == self.tenant_id)
        if load_id is not None:
            query = query.where(audit_log.c.load_id == load_id)
        with self.engine.connect() as conn:
            rows = conn.execute(query.order_by(audit_log.c.id)).all()
        return [
            AuditEntry(event=r.event, at=datetime.fromisoformat(r.at), data=json.loads(r.data))
            for r in rows
        ]

    def events(self, event: str) -> list[AuditEntry]:
        return [e for e in self.entries() if e.event == event]


class SqlIdempotencyStore:
    """Durable `IdempotencyStore`. Synchronous on purpose: called from tool middleware,
    one indexed read or insert per external action."""

    def __init__(self, engine: Engine, tenant_id: str = "") -> None:
        self.engine = engine
        self.tenant_id = tenant_id

    def begin(self, key: str, *, action: str, load_id: str | None = None) -> Claim:
        now = utcnow().isoformat()
        stmt = (
            _insert_for(self.engine)(outbox)
            .values(
                key=key,
                tenant_id=self.tenant_id,
                action=action,
                load_id=load_id,
                status="pending",
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=["key"])
            .returning(outbox.c.key)
        )
        where = outbox.c.key == key
        with write_transaction(self.engine) as conn:
            if conn.execute(stmt).first() is not None:
                # done before the outbox existed?
                legacy = conn.execute(
                    select(idempotency.c.result).where(idempotency.c.key == key)
                ).scalar_one_or_none()
                if legacy is None:
                    return Claim("new")
                conn.execute(update(outbox).where(where).values(status="done", result=legacy))
                return Claim("done", legacy)
            row = conn.execute(select(outbox.c.status, outbox.c.result).where(where)).one()
            if row.status == "done":
                return Claim("done", row.result)
            if row.status == "pending":  # started and never finished: the process stopped
                conn.execute(update(outbox).where(where).values(status="in_doubt", updated_at=now))
            return Claim("in_doubt")

    def finish(self, key: str, result: str) -> None:
        with write_transaction(self.engine) as conn:
            conn.execute(
                update(outbox)
                .where(outbox.c.key == key)
                .values(status="done", result=result, updated_at=utcnow().isoformat())
            )

    def get(self, key: str) -> str | None:
        with self.engine.connect() as conn:
            return conn.execute(
                select(idempotency.c.result).where(idempotency.c.key == key)
            ).scalar_one_or_none()

    def put(self, key: str, result: str) -> None:
        try:
            with write_transaction(self.engine) as conn:
                conn.execute(
                    insert(idempotency).values(
                        key=key, result=result, created_at=utcnow().isoformat()
                    )
                )
        except IntegrityError:
            pass  # first result wins; the action ran once
