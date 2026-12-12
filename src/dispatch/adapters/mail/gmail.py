"""Gmail over its REST API (httpx), with a user OAuth token.

    providers:
      mail:
        - provider: gmail
          options:
            processed_label: Dispatch/Processed
            # query: "in:inbox -category:promotions"   # optional: Gmail search syntax

Which mail is read is set in the tenant's `inbox` section: the whole inbox by default,
or only mail with one label (`inbox.label`); the worker adds the time window
(`after:`). An explicit `query` replaces `in:inbox` as the base of the search.

The OAuth client and the mailbox owner's refresh token come from .env
(GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN; `dispatch-spike mail auth`
writes them); the *_env options rename the variables, e.g. for two mailboxes.

Processed mail gets a label, shown in the label list but not on each message (every
email in a working inbox gets it); the read/unread state stays with the people who
use the mailbox. Polling (`list_unprocessed`) costs one list call plus one call per new
message. Push through Pub/Sub needs a public endpoint and comes later.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar, overload

import httpx

from dispatch.adapters.mail.mime import MAX_ATTACHMENT_BYTES, build_message, parse_message
from dispatch.infra.google_oauth import (
    CLIENT_ID_ENV,
    CLIENT_SECRET_ENV,
    REFRESH_TOKEN_ENV,
    GoogleUserToken,
)
from dispatch.ports.base import (
    AuthenticationError,
    Capability,
    NotFoundError,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.ports.mail import MailMessage, OutgoingMail
from dispatch.registry import register

log = logging.getLogger(__name__)

API = "https://gmail.googleapis.com/gmail/v1/users/"
RETRY_STATUSES = {429, 500, 502, 503, 504}
RATE_LIMIT_REASONS = {"rateLimitExceeded", "userRateLimitExceeded"}
MAX_ANSWERED = 40  # sent messages whose answers are looked for, newest first


def _rate_limited(response: httpx.Response) -> bool:
    """Gmail also reports quota limits as 403: those are retried, not auth errors."""
    if response.status_code != 403:
        return False
    try:
        errors = response.json()["error"].get("errors") or []
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return any(isinstance(e, dict) and e.get("reason") in RATE_LIMIT_REASONS for e in errors)


def label_query(name: str) -> str:
    """Gmail search syntax for a label name: `Dispatch/Processed` → `dispatch-processed`."""
    return "".join("-" if c in " /" else c for c in name.lower())


@register(Port.MAIL, "gmail")
class GmailMailbox:
    provider: ClassVar[str] = "gmail"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.MAIL_READ, Capability.MAIL_SEND}
    )

    def __init__(
        self,
        *,
        tenant_id: str,
        client_id_env: str = CLIENT_ID_ENV,
        client_secret_env: str = CLIENT_SECRET_ENV,
        refresh_token_env: str = REFRESH_TOKEN_ENV,
        env_file: str | None = None,  # tests; default: the .env the CLI loads
        query: str | None = None,
        processed_label: str = "Dispatch/Processed",
        user: str = "me",
        concurrency: int = 5,
        max_attachment_mb: int = MAX_ATTACHMENT_BYTES // (1024 * 1024),
        retry_delays: tuple[float, ...] = (1.0, 2.0, 4.0),
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,  # tests
    ) -> None:
        self.tenant_id = tenant_id
        self.token = GoogleUserToken(
            client_id_env=client_id_env,
            client_secret_env=client_secret_env,
            refresh_token_env=refresh_token_env,
            env_file=env_file,
        )
        self.query = query
        self.processed_label = processed_label
        self.base = f"{API}{user}"
        self.concurrency = concurrency
        self.max_attachment_bytes = max_attachment_mb * 1024 * 1024
        self.retry_delays = retry_delays
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._label_id: str | None = None
        self._address: str | None = None

    # --- port ------------------------------------------------------------------------

    def search(self, *, since: datetime | None, label: str | None) -> str:
        """The Gmail search for the mail to read: inbox (or label), time window."""
        parts = [self.query or ("" if label else "in:inbox")]
        if label:
            parts.append(f"label:{label_query(label)}")
        parts.append(f"after:{int(since.timestamp())}" if since else "newer_than:7d")
        return " ".join(p for p in parts if p)

    async def list_unprocessed(
        self,
        limit: int = 50,
        *,
        since: datetime | None = None,
        label: str | None = None,
        answers_to: Sequence[str] = (),
    ) -> list[MailMessage]:
        processed = await self.label_id(create=False)  # listing changes nothing in the mailbox
        q = f"{self.search(since=since, label=label)} -label:{label_query(self.processed_label)}"
        listed = await self._json("GET", "/messages", params={"q": q, "maxResults": limit})
        ids = [m["id"] for m in listed.get("messages", [])]
        if label and answers_to:
            ids += [i for i in await self._answers(answers_to, since, label) if i not in ids]
        gate = asyncio.Semaphore(self.concurrency)

        async def fetch(gmail_id: str) -> MailMessage | None:
            async with gate:
                return await self._fetch(gmail_id, processed)

        fetched = await asyncio.gather(*(fetch(i) for i in ids))
        messages = [m for m in fetched if m is not None]
        return sorted(messages, key=lambda m: m.received_at)

    async def _answers(
        self, message_ids: Sequence[str], since: datetime | None, label: str
    ) -> list[str]:
        """Unprocessed mail outside the label in the conversations of these messages of
        ours (found by Message-ID; Gmail search takes `OR`, not braces, for them)."""
        wanted = [m.strip().strip("<>") for m in message_ids[:MAX_ANSWERED]]
        terms = " OR ".join(f"rfc822msgid:{m}" for m in wanted if m and not set(m) & set(' "'))
        if not terms:
            return []
        found = await self._json("GET", "/messages", params={"q": terms, "maxResults": 100})
        sent = found.get("messages", [])
        threads, ours = {m["threadId"] for m in sent}, {m["id"] for m in sent}
        if not threads:
            return []
        q = (f"{self.search(since=since, label=None)} -label:{label_query(label)} "
             f"-label:{label_query(self.processed_label)}")  # fmt: skip
        listed = await self._json("GET", "/messages", params={"q": q, "maxResults": 100})
        return [m["id"] for m in listed.get("messages", [])
                if m.get("threadId") in threads and m["id"] not in ours]  # fmt: skip

    async def list_refs(
        self, *, since: datetime, label: str | None = None, limit: int = 2000
    ) -> list[str]:
        q = self.search(since=since, label=label)
        ids: list[str] = []
        page: str | None = None
        while len(ids) < limit:
            params: dict[str, Any] = {"q": q, "maxResults": min(500, limit - len(ids))}
            if page:
                params["pageToken"] = page
            listed = await self._json("GET", "/messages", params=params)
            ids += [m["id"] for m in listed.get("messages", [])]
            page = listed.get("nextPageToken")
            if not page:
                break
        return ids

    async def fetch(self, provider_ref: str, *, label: str | None = None) -> MailMessage | None:
        return await self._fetch(provider_ref, None)

    async def mark_processed(self, message: MailMessage) -> None:
        if not message.provider_ref:
            raise ValueError(f"{message.message_id} has no Gmail id (provider_ref)")
        await self._json(
            "POST",
            f"/messages/{message.provider_ref}/modify",
            json={"addLabelIds": [await self.label_id()]},
        )

    async def send(self, mail: OutgoingMail) -> str:
        msg = build_message(mail, sender=await self.address())
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
        body: dict[str, Any] = {"raw": raw}
        if mail.thread_id:
            body["threadId"] = mail.thread_id
        sent = await self._json("POST", "/messages/send", json=body)
        return await self._sent_message_id(str(sent["id"]), str(msg["Message-ID"]))

    async def _sent_message_id(self, gmail_id: str, given: str) -> str:
        """Gmail gives mail sent through the API a Message-ID of its own; answers point
        at that one. The mail is out by now: if it cannot be read, the given id is kept."""
        try:
            data = await self._json(
                "GET",
                f"/messages/{gmail_id}",
                params={"format": "metadata", "metadataHeaders": "Message-ID"},
            )
        except Exception:
            log.warning("Gmail message %s: cannot read its Message-ID", gmail_id, exc_info=True)
            return given
        headers = data.get("payload", {}).get("headers", [])
        found = (str(h.get("value", "")).strip() for h in headers
                 if str(h.get("name", "")).lower() == "message-id")  # fmt: skip
        return next((value for value in found if value), given)

    # --- helpers ---------------------------------------------------------------------

    @overload
    async def label_id(self) -> str: ...
    @overload
    async def label_id(self, *, create: bool) -> str | None: ...

    async def label_id(self, *, create: bool = True) -> str | None:
        """The processed label's id; created when the first email is marked."""
        if self._label_id is None:
            labels = (await self._json("GET", "/labels")).get("labels", [])
            found = next((x for x in labels if x["name"] == self.processed_label), None)
            if found is None:
                if not create:
                    return None
                found = await self._json(
                    "POST",
                    "/labels",
                    json={
                        "name": self.processed_label,
                        "labelListVisibility": "labelShow",
                        "messageListVisibility": "hide",  # no chip on every email
                    },
                )
                log.info("created Gmail label %s", self.processed_label)
            self._label_id = str(found["id"])
        return self._label_id

    async def address(self) -> str:
        if self._address is None:
            self._address = str((await self._json("GET", "/profile"))["emailAddress"])
        return self._address

    async def _fetch(self, gmail_id: str, processed_label: str | None) -> MailMessage | None:
        try:
            data = await self._json("GET", f"/messages/{gmail_id}", params={"format": "raw"})
        except NotFoundError:
            return None  # deleted between list and get
        if processed_label and processed_label in data.get("labelIds", []):
            return None  # the search did not exclude it; the label is the truth
        raw = base64.urlsafe_b64decode(data["raw"] + "=" * (-len(data["raw"]) % 4))
        received = datetime.fromtimestamp(int(data["internalDate"]) / 1000, UTC)
        try:
            return parse_message(
                raw,
                provider_ref=gmail_id,
                thread_id=data.get("threadId"),
                received_at=received,
                max_attachment_bytes=self.max_attachment_bytes,
            )
        except Exception:
            log.exception("cannot parse Gmail message %s; it stays unprocessed", gmail_id)
            return None

    async def _json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        refreshed = False
        delays = iter(self.retry_delays)
        while True:
            token = await self.token.access_token(self.client, force=refreshed)
            try:
                response = await self.client.request(
                    method,
                    self.base + path,
                    headers={"Authorization": f"Bearer {token}"},
                    **kwargs,
                )
            except httpx.TransportError as exc:
                response = None
                error: str = str(exc)
            if response is not None:
                if response.status_code == 401 and not refreshed:
                    refreshed = True  # revoked or expired early: refresh once
                    continue
                if response.status_code not in RETRY_STATUSES and not _rate_limited(response):
                    return self._result(response, method, path)
                error = f"HTTP {response.status_code}"
            delay = next(delays, None)
            if delay is None:
                raise ProviderUnavailableError(f"Gmail {method} {path}: {error}")
            await asyncio.sleep(delay)

    @staticmethod
    def _result(response: httpx.Response, method: str, path: str) -> dict[str, Any]:
        if response.is_success:
            return response.json() if response.content else {}
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text[:200]
        where = f"Gmail {method} {path}: HTTP {response.status_code}: {message}"
        if response.status_code in (401, 403):
            raise AuthenticationError(where)
        if response.status_code == 404:
            raise NotFoundError(where)
        raise PortError(where)

    async def aclose(self) -> None:
        await self.client.aclose()
