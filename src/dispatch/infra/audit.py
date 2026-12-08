"""Audit log of agent actions and policy decisions.

Phase 0 keeps entries in memory; the durable Postgres sink comes with the
system database in phase 1. Callers depend only on `AuditSink`.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from dispatch.domain.models import utcnow

log = logging.getLogger("dispatch.audit")


class AuditEntry(BaseModel):
    event: str
    at: datetime = Field(default_factory=utcnow)
    data: dict[str, Any] = Field(default_factory=dict)


class AuditSink(Protocol):
    def record(self, event: str, **data: Any) -> None: ...


class MemoryAuditLog:
    def __init__(self) -> None:
        self.entries: list[AuditEntry] = []

    def record(self, event: str, **data: Any) -> None:
        entry = AuditEntry(event=event, data=data)
        self.entries.append(entry)
        log.info("%s %s", event, data)

    def events(self, event: str) -> list[AuditEntry]:
        return [e for e in self.entries if e.event == event]
