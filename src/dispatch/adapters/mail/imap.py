"""Any IMAP mailbox (Outlook.com, Yahoo, Zoho, a hosting provider; Gmail with an app
password), and SMTP for sending.

    providers:
      mail:
        - provider: imap
          options:
            host: imap.example.com
            username_env: IMAP_USERNAME
            password_env: IMAP_PASSWORD        # an app password, never in YAML
            folder: INBOX
            smtp_host: smtp.example.com        # optional: enables sending

The tenant's `inbox.label` names another folder to read instead of `folder` (Gmail
labels are IMAP folders). Processed mail gets the keyword `$DispatchProcessed` (or
moves to `processed_folder`).
Messages are read with BODY.PEEK, so nothing is marked as read. imaplib is blocking:
each call opens a connection in a worker thread, which is simple and survives
dropped connections; polling every 30-60 seconds makes the cost negligible.
"""

from __future__ import annotations

import asyncio
import imaplib
import logging
import os
import re
import smtplib
import ssl
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

from dispatch.adapters.mail.mime import MAX_ATTACHMENT_BYTES, build_message, parse_message
from dispatch.ports.base import (
    AuthenticationError,
    Capability,
    CapabilityNotSupportedError,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.ports.mail import MailMessage, OutgoingMail
from dispatch.registry import register

log = logging.getLogger(__name__)


def _env(name: str | None, what: str) -> str:
    value = os.environ.get(name) if name else None
    if not value:
        raise AuthenticationError(f"environment variable {name} is not set ({what})")
    return value


def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _ok(result: tuple[str, list[Any]], what: str) -> list[Any]:
    status, data = result
    if status != "OK":
        raise PortError(f"IMAP {what}: {status} {data!r}")
    return data


@register(Port.MAIL, "imap")
class ImapMailbox:
    provider: ClassVar[str] = "imap"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.MAIL_READ, Capability.MAIL_SEND}
    )

    def __init__(
        self,
        *,
        tenant_id: str,
        host: str,
        port: int = 993,
        username: str | None = None,
        username_env: str | None = "IMAP_USERNAME",
        password_env: str = "IMAP_PASSWORD",
        folder: str = "INBOX",
        since_days: int = 7,
        processed_keyword: str = "$DispatchProcessed",
        processed_folder: str | None = None,
        smtp_host: str | None = None,
        smtp_port: int = 587,  # 587 STARTTLS; 465 implicit TLS
        from_address: str | None = None,
        max_attachment_mb: int = MAX_ATTACHMENT_BYTES // (1024 * 1024),
        timeout: float = 30.0,
        connect: Callable[[], Any] | None = None,  # tests: returns an IMAP4-like object
    ) -> None:
        self.tenant_id = tenant_id
        self.host, self.port = host, port
        self._username, self.username_env = username, username_env
        self.password_env = password_env
        self.folder = folder
        self.since_days = since_days
        self.processed_keyword = processed_keyword
        self.processed_folder = processed_folder
        self.smtp_host, self.smtp_port = smtp_host, smtp_port
        self.from_address = from_address
        self.max_attachment_bytes = max_attachment_mb * 1024 * 1024
        self.timeout = timeout
        self._connect = connect
        self._folders: dict[str, str] = {}  # provider_ref → folder it was read from

    # --- port ------------------------------------------------------------------------

    async def list_unprocessed(
        self,
        limit: int = 50,
        *,
        since: datetime | None = None,
        label: str | None = None,
        answers_to: Sequence[str] = (),  # not looked for: IMAP reads the folder only
    ) -> list[MailMessage]:
        return await asyncio.to_thread(self._list, limit, since, label)

    async def list_refs(
        self, *, since: datetime, label: str | None = None, limit: int = 2000
    ) -> list[str]:
        return await asyncio.to_thread(self._refs, since, label, limit)

    async def fetch(self, provider_ref: str, *, label: str | None = None) -> MailMessage | None:
        return await asyncio.to_thread(self._fetch_ref, provider_ref, label)

    async def mark_processed(self, message: MailMessage) -> None:
        await asyncio.to_thread(self._mark, message)

    async def send(self, mail: OutgoingMail) -> str:
        if not self.smtp_host:
            raise CapabilityNotSupportedError("imap: set smtp_host to send mail")
        return await asyncio.to_thread(self._send, mail)

    # --- IMAP ------------------------------------------------------------------------

    @property
    def username(self) -> str:
        return self._username or _env(self.username_env, "IMAP username")

    @contextmanager
    def _session(self, folder: str | None = None) -> Iterator[tuple[Any, str]]:
        """A logged-in connection with the folder selected, and its UIDVALIDITY."""
        try:
            conn = self._connect() if self._connect else self._open()
        except (OSError, imaplib.IMAP4.abort) as exc:
            raise ProviderUnavailableError(f"IMAP {self.host}: {exc}") from exc
        try:
            try:
                conn.login(self.username, _env(self.password_env, "IMAP password"))
            except imaplib.IMAP4.error as exc:
                raise AuthenticationError(f"IMAP login to {self.host} failed: {exc}") from exc
            folder = folder or self.folder
            _ok(conn.select(_quote(folder)), f"SELECT {folder}")
            _, validity = conn.response("UIDVALIDITY")
            yield conn, (validity[0].decode() if validity and validity[0] else "0")
        except (OSError, imaplib.IMAP4.abort) as exc:
            raise ProviderUnavailableError(f"IMAP {self.host}: {exc}") from exc
        finally:
            with suppress(Exception):  # the session is over either way
                conn.logout()

    def _open(self) -> imaplib.IMAP4:
        context = ssl.create_default_context()
        return imaplib.IMAP4_SSL(self.host, self.port, ssl_context=context, timeout=self.timeout)

    def _search(self, conn: Any, since: datetime, *criteria: str) -> list[str]:
        """UIDs received since then. SEARCH SINCE counts whole days, so the exact
        moment is checked on INTERNALDATE, fetched alone (no message bodies)."""
        data = _ok(conn.uid("SEARCH", None, "SINCE", f"{since:%d-%b-%Y}", *criteria), "SEARCH")
        uids = [u.decode() for u in ((data[0] or b"").split() if data else [])]
        if not uids:
            return []
        dates = _ok(conn.uid("FETCH", ",".join(uids), "(INTERNALDATE)"), "FETCH INTERNALDATE")
        received: dict[str, datetime] = {}
        for line in dates:
            line = line[0] if isinstance(line, tuple) else line
            uid = re.search(rb"UID (\d+)", line) if isinstance(line, bytes) else None
            parsed = imaplib.Internaldate2tuple(line) if uid else None
            if uid and parsed:
                received[uid.group(1).decode()] = datetime.fromtimestamp(time.mktime(parsed), UTC)
        return [u for u in uids if u not in received or received[u] >= since]

    def _list(self, limit: int, since: datetime | None, label: str | None) -> list[MailMessage]:
        since = since or datetime.now(UTC) - timedelta(days=self.since_days)
        folder = label or self.folder
        with self._session(folder) as (conn, validity):
            self._check_keywords(conn)
            uids = self._search(conn, since, "UNKEYWORD", self.processed_keyword)
            messages = []
            for uid in uids[-limit:]:  # the newest `limit`, processed oldest first
                message = self._fetch(conn, validity, uid)
                if message is not None:
                    self._folders[f"{validity}:{uid}"] = folder
                    messages.append(message)
        return sorted(messages, key=lambda m: m.received_at)

    def _refs(self, since: datetime, label: str | None, limit: int) -> list[str]:
        with self._session(label) as (conn, validity):
            return [f"{validity}:{uid}" for uid in self._search(conn, since)[-limit:]]

    def _fetch_ref(self, provider_ref: str, label: str | None) -> MailMessage | None:
        ref_validity, _, uid = provider_ref.partition(":")
        folder = label or self.folder
        with self._session(folder) as (conn, validity):
            if not uid or ref_validity != validity:
                return None  # the folder was rebuilt: the ref no longer points anywhere
            message = self._fetch(conn, validity, uid)
        if message is not None:
            self._folders[provider_ref] = folder
        return message

    def _check_keywords(self, conn: Any) -> None:
        if self.processed_folder:
            return
        _, flags = conn.response("PERMANENTFLAGS")
        if flags and flags[0] is not None and b"\\*" not in flags[0]:
            raise CapabilityNotSupportedError(
                f"IMAP {self.host} does not allow custom keywords; set processed_folder"
            )

    def _fetch(self, conn: Any, validity: str, uid: str) -> MailMessage | None:
        data = _ok(conn.uid("FETCH", uid, "(UID INTERNALDATE BODY.PEEK[])"), f"FETCH {uid}")
        raw = next((item[1] for item in data if isinstance(item, tuple)), None)
        if raw is None:
            return None  # expunged meanwhile
        meta = b" ".join(
            item[0] if isinstance(item, tuple) else item
            for item in data
            if isinstance(item, (tuple, bytes))
        )
        received = None
        if parsed := imaplib.Internaldate2tuple(meta):
            received = datetime.fromtimestamp(time.mktime(parsed), UTC)
        try:
            return parse_message(
                raw,
                provider_ref=f"{validity}:{uid}",
                received_at=received,
                max_attachment_bytes=self.max_attachment_bytes,
            )
        except Exception:
            log.exception("cannot parse IMAP message %s; it stays unprocessed", uid)
            return None

    def _mark(self, message: MailMessage) -> None:
        folder = self._folders.get(message.provider_ref or "", self.folder)
        with self._session(folder) as (conn, validity):
            uid = self._uid_of(conn, validity, message)
            if uid is None:
                log.warning("IMAP message %s is gone; nothing to mark", message.message_id)
                return
            if self.processed_folder:
                _ok(conn.uid("MOVE", uid, _quote(self.processed_folder)), "MOVE")
            else:
                _ok(conn.uid("STORE", uid, "+FLAGS", f"({self.processed_keyword})"), "STORE")

    def _uid_of(self, conn: Any, validity: str, message: MailMessage) -> str | None:
        ref_validity, _, uid = (message.provider_ref or "").partition(":")
        if uid and ref_validity == validity:
            return uid
        # the folder was rebuilt (UIDVALIDITY changed) or the ref is missing: look it up
        data = _ok(
            conn.uid("SEARCH", None, "HEADER", "Message-ID", _quote(message.message_id)),
            "SEARCH",
        )
        found = (data[0] or b"").split() if data else []
        return found[-1].decode() if found else None

    # --- SMTP ------------------------------------------------------------------------

    def _send(self, mail: OutgoingMail) -> str:
        assert self.smtp_host
        sender = self.from_address or self.username
        msg = build_message(mail, sender=sender)
        context = ssl.create_default_context()
        try:
            if self.smtp_port == 465:
                smtp: smtplib.SMTP = smtplib.SMTP_SSL(
                    self.smtp_host, self.smtp_port, context=context, timeout=self.timeout
                )
            else:
                smtp = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=self.timeout)
                smtp.starttls(context=context)
            with smtp:
                smtp.login(self.username, _env(self.password_env, "SMTP password"))
                smtp.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise AuthenticationError(f"SMTP login to {self.smtp_host} failed") from exc
        except (OSError, smtplib.SMTPServerDisconnected) as exc:
            raise ProviderUnavailableError(f"SMTP {self.smtp_host}: {exc}") from exc
        return str(msg["Message-ID"])
