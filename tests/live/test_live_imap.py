"""IMAP against a real mailbox, read-only: nothing is marked, moved or sent. Free.

Needs IMAP_USERNAME and IMAP_PASSWORD; for Gmail an app password (Google Account →
Security → 2-Step Verification → App passwords). IMAP_HOST is needed unless the address
is a Gmail one. DISPATCH_TEST_IMAP_LABEL also reads one Gmail label (an IMAP folder).
"""

from __future__ import annotations

import imaplib
import os
import re
import ssl
from datetime import UTC, datetime, timedelta

import pytest
from dotenv import load_dotenv

from dispatch.adapters.mail.imap import ImapMailbox

pytestmark = pytest.mark.live
load_dotenv(override=False)

USER = os.environ.get("IMAP_USERNAME") or ""
PASSWORD = os.environ.get("IMAP_PASSWORD") or ""
GMAIL = USER.lower().endswith(("@gmail.com", "@googlemail.com"))
HOST = os.environ.get("IMAP_HOST") or ("imap.gmail.com" if GMAIL else "")
LABEL = os.environ.get("DISPATCH_TEST_IMAP_LABEL")


@pytest.fixture
def box() -> ImapMailbox:
    if not (USER and PASSWORD and HOST):
        pytest.skip("IMAP_USERNAME and IMAP_PASSWORD (and IMAP_HOST off Gmail) not set")
    return ImapMailbox(tenant_id="live", host=HOST)


def flags(uids: list[str], folder: str = "INBOX") -> dict[str, set[str]]:
    """Each message's flags, read on a read-only connection of its own."""
    if not uids:
        return {}
    conn = imaplib.IMAP4_SSL(HOST, ssl_context=ssl.create_default_context(), timeout=30)
    try:
        conn.login(USER, PASSWORD)
        conn.select(f'"{folder}"', readonly=True)
        _, data = conn.uid("FETCH", ",".join(uids), "(FLAGS)")
    finally:
        conn.logout()
    found: dict[str, set[str]] = {}
    for line in data:
        text = line.decode() if isinstance(line, bytes) else ""
        uid, marks = re.search(r"UID (\d+)", text), re.search(r"FLAGS \(([^)]*)\)", text)
        if uid and marks:
            found[uid.group(1)] = set(marks.group(1).split())
    return found


async def test_reads_the_last_week_without_changing_anything(box: ImapMailbox) -> None:
    since = datetime.now(UTC) - timedelta(days=7)
    refs = await box.list_refs(since=since, limit=50)
    before = flags([ref.split(":")[1] for ref in refs])

    messages = await box.list_unprocessed(limit=3, since=since)
    for message in messages:
        assert message.provider_ref and ":" in message.provider_ref  # UIDVALIDITY:UID
        assert message.message_id and message.received_at >= since - timedelta(days=1)
    # An unread email, downloaded on purpose: it must stay unread.
    unread = [r for r in reversed(refs) if "\\Seen" not in before.get(r.split(":")[1], {"?"})]
    if unread:
        fetched = await box.fetch(unread[0])
        assert fetched is not None and fetched.message_id

    # Only the emails downloaded here: a person may read others meanwhile.
    downloaded = sorted(
        {ref.split(":")[1] for ref in [*(unread[:1]), *(m.provider_ref or "" for m in messages)]}
        - {""}
    )
    after = flags(downloaded)
    assert {uid: after[uid] for uid in downloaded} == {uid: before[uid] for uid in downloaded}
    if not unread:
        pytest.skip("listing works; no unread email in the last week to prove read marks stay")


async def test_a_label_is_read_as_a_folder(box: ImapMailbox) -> None:
    if not LABEL:
        pytest.skip("DISPATCH_TEST_IMAP_LABEL not set")
    since = datetime.now(UTC) - timedelta(days=30)
    messages = await box.list_unprocessed(limit=5, since=since, label=LABEL)
    assert all(m.provider_ref for m in messages)
