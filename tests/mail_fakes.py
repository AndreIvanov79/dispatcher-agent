"""Fake mail servers for adapter tests: the Gmail REST API and an IMAP4 connection."""

from __future__ import annotations

import base64
import imaplib
import json
import re
import time
from dataclasses import dataclass, field
from email import message_from_bytes
from email.message import EmailMessage
from typing import Any

import httpx


def make_raw(
    subject: str = "Tender S-100",
    *,
    body: str | None = "Shipment S-100, Boston MA to Newark NJ",
    html: str | None = None,
    message_id: str | None = "<s100@shipper.example>",
    sender: str = "Tenders Desk <Tenders@Shipper.example>",
    date: str = "Mon, 07 Dec 2026 10:00:00 +0000",
    pdf: bytes | None = None,
    logo: bool = False,
) -> bytes:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = "Dispatch <dispatch@acme.example>"
    msg["Cc"] = "ops@acme.example"
    msg["Subject"] = subject
    msg["Date"] = date
    if message_id:
        msg["Message-ID"] = message_id
    if body is not None:
        msg.set_content(body)
    if html is not None:
        if body is None:
            msg.set_content(html, subtype="html")
        else:
            msg.add_alternative(html, subtype="html")
    if logo:
        msg.add_attachment(
            b"\x89PNG", maintype="image", subtype="png", filename="logo.png", disposition="inline"
        )
    if pdf is not None:
        msg.add_attachment(pdf, maintype="application", subtype="pdf", filename="tender.pdf")
    return msg.as_bytes()


# --- Gmail ---------------------------------------------------------------------------


@dataclass
class GmailMessage:
    raw: bytes
    thread_id: str
    internal_ms: int
    labels: set[str] = field(default_factory=lambda: {"INBOX"})


class FakeGmail:
    """Enough of gmail.googleapis.com and oauth2.googleapis.com/token."""

    def __init__(self) -> None:
        self.messages: dict[str, GmailMessage] = {}
        self.labels: dict[str, str] = {"INBOX": "INBOX"}  # id -> name
        self.token = "fresh-token"
        self.refreshes = 0
        self.rotate_refresh_token: str | None = None  # Google may issue a new one
        self.fail: list[int] = []  # statuses for the next API calls
        self.fail_body: dict[str, Any] = {"message": "injected"}
        self.search_ignores_label = False  # a search that fails to exclude processed mail
        self.sent: list[dict[str, Any]] = []
        self.sent_lookup_fails = False  # reading a sent message's Message-ID fails
        self.queries: list[str] = []
        self.page_size: int | None = None  # results per page of messages.list
        self.gets = 0

    def add(
        self,
        gmail_id: str,
        raw: bytes,
        *,
        internal_ms: int = 1_765_101_600_000,
        thread: str | None = None,
        labels: set[str] | None = None,
    ) -> None:
        message = GmailMessage(raw, thread or f"thr-{gmail_id}", internal_ms)
        message.labels |= labels or set()
        self.messages[gmail_id] = message

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth2.googleapis.com":
            self.refreshes += 1
            form = dict(x.split("=", 1) for x in request.content.decode().split("&"))
            if form.get("refresh_token") != "refresh-1":
                return httpx.Response(400, json={"error": "invalid_grant"})
            body = {"access_token": self.token, "expires_in": 3599}
            if self.rotate_refresh_token:
                body["refresh_token"] = self.rotate_refresh_token
            return httpx.Response(200, json=body)
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"error": {"message": "Invalid Credentials"}})
        if self.fail:
            return httpx.Response(self.fail.pop(0), json={"error": self.fail_body})
        path = request.url.path.removeprefix("/gmail/v1/users/me")
        method = request.method
        if (method, path) == ("GET", "/profile"):
            return httpx.Response(200, json={"emailAddress": "dispatch@acme.example"})
        if (method, path) == ("GET", "/labels"):
            labels = [{"id": i, "name": n} for i, n in self.labels.items()]
            return httpx.Response(200, json={"labels": labels})
        if (method, path) == ("POST", "/labels"):
            name = json.loads(request.content)["name"]
            label_id = f"Label_{len(self.labels)}"
            self.labels[label_id] = name
            return httpx.Response(200, json={"id": label_id, "name": name})
        if (method, path) == ("GET", "/messages"):
            q = request.url.params["q"]
            self.queries.append(q)
            excluded = {i for i, n in self.labels.items() if f"-label:{_q(n)}" in q}
            required = {i for i, n in self.labels.items()
                        if re.search(rf"(?<!-)label:{re.escape(_q(n))}(\s|$)", q)}  # fmt: skip
            wanted = set(re.findall(r"rfc822msgid:(\S+)", q))  # joined by OR
            ids = [
                {"id": i, "threadId": m.thread_id}
                for i, m in sorted(self.messages.items(), key=lambda kv: -kv[1].internal_ms)
                if (self.search_ignores_label or not (m.labels & excluded))
                and required <= m.labels
                and (not wanted or _rfc822_id(m.raw) in wanted)
            ]
            start = int(request.url.params.get("pageToken", 0))
            size = min(int(request.url.params["maxResults"]), self.page_size or 500)
            body: dict[str, Any] = {"messages": ids[start : start + size]} if ids else {}
            if start + size < len(ids):
                body["nextPageToken"] = str(start + size)
            return httpx.Response(200, json=body)
        if (method, path) == ("POST", "/messages/send"):
            body = json.loads(request.content)
            self.sent.append(body)
            return httpx.Response(200, json={"id": f"sent-{len(self.sent)}"})
        if m := re.fullmatch(r"/messages/sent-(\d+)", path):  # Gmail's own Message-ID
            assert request.url.params["format"] == "metadata"
            if self.sent_lookup_fails:
                return httpx.Response(503, json={"error": {"message": "backend error"}})
            header = {"name": "Message-Id", "value": f"<CAsent{m.group(1)}@mail.gmail.com>"}
            return httpx.Response(200, json={"id": f"sent-{m.group(1)}",
                                              "payload": {"headers": [header]}})  # fmt: skip
        if m := re.fullmatch(r"/messages/([^/]+)(/modify)?", path):
            msg = self.messages.get(m.group(1))
            if msg is None:
                return httpx.Response(404, json={"error": {"message": "Not Found"}})
            if m.group(2):
                msg.labels |= set(json.loads(request.content).get("addLabelIds", []))
                return httpx.Response(200, json={"id": m.group(1)})
            self.gets += 1
            return httpx.Response(
                200,
                json={
                    "id": m.group(1),
                    "threadId": msg.thread_id,
                    "internalDate": str(msg.internal_ms),
                    "labelIds": sorted(msg.labels),
                    "raw": base64.urlsafe_b64encode(msg.raw).decode().rstrip("="),
                },
            )
        return httpx.Response(500, json={"error": {"message": f"unrouted {method} {path}"}})


def _rfc822_id(raw: bytes) -> str:
    return str(message_from_bytes(raw)["Message-ID"] or "").strip().strip("<>")


def _q(name: str) -> str:
    return "".join("-" if c in " /" else c for c in name.lower())


# --- IMAP ----------------------------------------------------------------------------


def internaldate(seconds_ago: float = 3600) -> str:
    """IMAP INTERNALDATE, quoted, for a moment `seconds_ago` before now."""
    return imaplib.Time2Internaldate(time.time() - seconds_ago)


@dataclass
class ImapMessage:
    raw: bytes
    internaldate: str = field(default_factory=internaldate)
    flags: set[str] = field(default_factory=set)


class FakeImapServer:
    def __init__(self, password: str = "app-password") -> None:
        self.password = password
        self.folders: dict[str, dict[int, ImapMessage]] = {"INBOX": {}, "Processed": {}}
        self.uidvalidity = 7
        self.next_uid = 1
        self.keywords_allowed = True
        self.connections = 0
        self.commands: list[tuple[Any, ...]] = []

    def add(self, raw: bytes, folder: str = "INBOX") -> int:
        uid = self.next_uid
        self.next_uid += 1
        self.folders[folder][uid] = ImapMessage(raw)
        return uid

    def connect(self) -> FakeImapConnection:
        self.connections += 1
        return FakeImapConnection(self)


class FakeImapConnection:
    """The imaplib.IMAP4 calls the adapter makes, with imaplib's return shapes."""

    def __init__(self, server: FakeImapServer) -> None:
        self.server = server
        self.folder: str | None = None
        self.untagged: dict[str, list[bytes]] = {}

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        if password != self.server.password:
            raise imaplib.IMAP4.error("[AUTHENTICATIONFAILED] Invalid credentials")
        return "OK", [b"LOGIN completed"]

    def select(self, mailbox: str) -> tuple[str, list[bytes]]:
        self.folder = mailbox.strip('"')
        flags = rb"(\Seen \Flagged \*)" if self.server.keywords_allowed else rb"(\Seen \Flagged)"
        self.untagged = {
            "UIDVALIDITY": [str(self.server.uidvalidity).encode()],
            "PERMANENTFLAGS": [flags],
        }
        return "OK", [str(len(self.server.folders[self.folder])).encode()]

    def response(self, code: str) -> tuple[str, list[bytes | None]]:
        return code, list(self.untagged.pop(code, [None]))

    def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
        self.server.commands.append((command, *args))
        assert self.folder is not None
        box = self.server.folders[self.folder]
        if command == "SEARCH":
            criteria = [a for a in args if a is not None]
            uids = sorted(box)
            if "UNKEYWORD" in criteria:
                kw = criteria[criteria.index("UNKEYWORD") + 1]
                uids = [u for u in uids if kw not in box[u].flags]
            if "HEADER" in criteria:
                wanted = criteria[criteria.index("HEADER") + 2].strip('"')
                uids = [u for u in uids if f"Message-ID: {wanted}".encode() in box[u].raw]
            return "OK", [" ".join(map(str, uids)).encode()]
        if command == "FETCH" and args[1] == "(INTERNALDATE)":
            lines = [
                f"{n} (UID {u} INTERNALDATE {box[int(u)].internaldate})".encode()
                for n, u in enumerate(str(args[0]).split(","), 1)
                if int(u) in box
            ]
            return "OK", lines
        uid = int(args[0])
        if command == "FETCH":
            msg = box.get(uid)
            if msg is None:
                return "OK", [None]
            assert "BODY.PEEK[]" in args[1]  # never mark as read
            head = f"1 (UID {uid} INTERNALDATE {msg.internaldate} BODY[] {{{len(msg.raw)}}}"
            return "OK", [(head.encode(), msg.raw), b")"]
        if command == "STORE":
            box[uid].flags |= set(args[2].strip("()").split())
            return "OK", [f"1 (FLAGS ({' '.join(box[uid].flags)}))".encode()]
        if command == "MOVE":
            self.server.folders[args[1].strip('"')][uid] = box.pop(uid)
            return "OK", [None]
        raise AssertionError(command)

    def logout(self) -> tuple[str, list[bytes]]:
        return "BYE", [b"logging out"]
