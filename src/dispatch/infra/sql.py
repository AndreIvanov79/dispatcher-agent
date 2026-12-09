"""SQLAlchemy engines from the URLs people actually write.

    data/demo.sqlite, sqlite:///data/demo.sqlite   → SQLite file (stdlib driver)
    postgresql://user:pass@host/db                 → Postgres through psycopg 3
    memory                                         → in-memory SQLite (tests)

Engines are synchronous; async callers go through `asyncio.to_thread`. One code path
for every dialect, no async driver differences, and blocking stays off the event loop.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, StaticPool, create_engine, event


def normalize_url(url: str) -> str:
    if url == "memory":
        return "sqlite://"
    if url.startswith(("postgres://", "postgresql://")):
        return "postgresql+psycopg://" + url.split("://", 1)[1]
    if "://" not in url:  # a bare path
        return f"sqlite:///{url}"
    return url


def resolve_url(url: str | None, url_env: str | None) -> str:
    """URL from config, or from an environment variable so passwords stay out of YAML."""
    if url_env:
        value = os.environ.get(url_env)
        if not value:
            raise ValueError(f"environment variable {url_env} is not set (database URL)")
        return value
    if not url:
        raise ValueError("a database url or url_env is required")
    return url


def make_engine(url: str, **kwargs: Any) -> Engine:
    url = normalize_url(url)
    if url.startswith("sqlite"):
        path = url.removeprefix("sqlite:///")
        if path and path != url and not path.startswith(":memory:"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        if url == "sqlite://":  # one shared in-memory database for every connection
            kwargs.setdefault("poolclass", StaticPool)
        kwargs.setdefault("connect_args", {"check_same_thread": False, "timeout": 30})
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _pragmas(dbapi_conn: Any, _: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()

        return engine
    kwargs.setdefault("pool_pre_ping", True)
    return create_engine(url, **kwargs)


@contextmanager
def write_transaction(engine: Engine) -> Iterator[Connection]:
    """A transaction that takes the write lock up front.

    SQLite: `BEGIN IMMEDIATE`, so a second writer waits instead of failing with
    "database is locked" when it upgrades a stale read. Elsewhere a normal
    transaction; callers lock rows with `SELECT ... FOR UPDATE`.
    """
    if engine.dialect.name != "sqlite":
        with engine.begin() as conn:
            yield conn
        return
    with engine.connect() as raw:
        conn = raw.execution_options(isolation_level="AUTOCOMMIT")
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.exec_driver_sql("ROLLBACK")
            raise
        conn.exec_driver_sql("COMMIT")
