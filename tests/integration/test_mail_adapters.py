"""Gmail and IMAP adapters against fake servers."""

from __future__ import annotations

import base64
import smtplib
from datetime import UTC, datetime, timedelta
from email import message_from_bytes
from pathlib import Path
from typing import Any

import pytest

from dispatch.adapters.mail.gmail import GmailMailbox, label_query
from dispatch.adapters.mail.imap import ImapMailbox
from dispatch.config import ProviderConfig
from dispatch.ports.base import (
    AuthenticationError,
    CapabilityNotSupportedError,
    Port,
    ProviderUnavailableError,
)
from dispatch.ports.mail import MailMessage, OutgoingMail
from dispatch.registry import create_adapter
from tests.mail_fakes import FakeGmail, FakeImapServer, internaldate, make_raw

# --- Gmail ---------------------------------------------------------------------------


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Gmail credentials as `mail auth` leaves them: in the environment (.env)."""
    monkeypatch.setenv("GMAIL_CLIENT_ID", "cid")
    monkeypatch.setenv("GMAIL_CLIENT_SECRET", "csecret")
    monkeypatch.setenv("GMAIL_REFRESH_TOKEN", "refresh-1")
    return tmp_path / ".env"  # what a re-authorization rewrites; never the project's


def write(path: Path, text: str) -> None:
    path.write_text(text)


def env_state(path: Path) -> tuple[str, int]:
    return path.read_text(), path.stat().st_mode & 0o777


def files(folder: Path) -> list[Path]:
    return list(folder.iterdir())


def gmail(fake: FakeGmail, env_file: Path, **options: Any) -> GmailMailbox:
    return GmailMailbox(
        tenant_id="t",
        env_file=str(env_file),
        transport=fake.transport(),
        retry_delays=(0, 0),
        **options,
    )


@pytest.fixture
def fake() -> FakeGmail:
    fake = FakeGmail()
    fake.add("g-old", make_raw("older", message_id="<old@x>"), internal_ms=1_000)
    fake.add("g-new", make_raw("newer", message_id="<new@x>", pdf=b"%PDF"), internal_ms=2_000)
    return fake


def test_label_query() -> None:
    assert label_query("Dispatch/Processed") == "dispatch-processed"
    assert label_query("Load Tenders") == "load-tenders"


def test_gmail_is_registered() -> None:
    box = create_adapter(Port.MAIL, ProviderConfig(provider="gmail"), tenant_id="t")
    assert isinstance(box, GmailMailbox)


async def test_gmail_lists_oldest_first_and_labels_processed_mail(
    fake: FakeGmail, env_file: Path
) -> None:
    box = gmail(fake, env_file)
    messages = await box.list_unprocessed()
    assert [m.message_id for m in messages] == ["<old@x>", "<new@x>"]
    assert messages[1].provider_ref == "g-new" and messages[1].thread_id == "thr-g-new"
    assert [a.filename for a in messages[1].attachments] == ["tender.pdf"]
    assert "Dispatch/Processed" not in fake.labels.values()  # listing changes nothing
    assert fake.queries == ["in:inbox newer_than:7d -label:dispatch-processed"]

    await box.mark_processed(messages[0])
    assert "Dispatch/Processed" in fake.labels.values()  # created on the first mark
    assert [m.message_id for m in await box.list_unprocessed()] == ["<new@x>"]
    assert "UNREAD" not in fake.messages["g-old"].labels  # read state is not touched


async def test_gmail_double_checks_labels_when_search_misses(
    fake: FakeGmail, env_file: Path
) -> None:
    box = gmail(fake, env_file)
    await box.mark_processed((await box.list_unprocessed())[0])
    fake.search_ignores_label = True
    assert [m.message_id for m in await box.list_unprocessed()] == ["<new@x>"]


async def test_gmail_keeps_the_access_token_in_memory_only(
    fake: FakeGmail, env_file: Path, tmp_path: Path
) -> None:
    box = gmail(fake, env_file)
    await box.list_unprocessed()
    await box.list_unprocessed()
    assert fake.refreshes == 1  # one refresh per hour, not per call
    assert files(tmp_path) == []  # nothing written anywhere


async def test_gmail_refreshes_once_on_401(fake: FakeGmail, env_file: Path) -> None:
    box = gmail(fake, env_file)
    await box.list_unprocessed()
    fake.token = "rotated-token"  # the access token was revoked early
    await box.list_unprocessed()
    assert fake.refreshes == 2


async def test_gmail_revoked_consent_is_an_auth_error(
    fake: FakeGmail, env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GMAIL_REFRESH_TOKEN", "revoked")
    with pytest.raises(AuthenticationError, match="invalid_grant"):
        await gmail(fake, env_file).list_unprocessed()


async def test_gmail_picks_up_a_new_consent_without_a_restart(
    fake: FakeGmail, env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GMAIL_REFRESH_TOKEN", "revoked")
    box = gmail(fake, env_file)
    with pytest.raises(AuthenticationError, match="invalid_grant"):
        await box.list_unprocessed()
    write(env_file, "GMAIL_REFRESH_TOKEN=refresh-1\n")  # `mail auth` rewrote .env
    assert len(await box.list_unprocessed()) == 2  # the next pass reads it


async def test_gmail_saves_a_rotated_refresh_token_to_env(fake: FakeGmail, env_file: Path) -> None:
    write(env_file, "# keep me\nOTHER=1\nGMAIL_REFRESH_TOKEN=refresh-1\n")
    fake.rotate_refresh_token = "refresh-2"
    await gmail(fake, env_file).list_unprocessed()
    assert env_state(env_file) == ("# keep me\nOTHER=1\nGMAIL_REFRESH_TOKEN=refresh-2\n", 0o600)


async def test_gmail_quota_403_is_retried_not_an_auth_error(
    fake: FakeGmail, env_file: Path
) -> None:
    box = gmail(fake, env_file)
    quota = {"domain": "usageLimits", "reason": "userRateLimitExceeded"}
    fake.fail_body = {"message": "User Rate Limit Exceeded", "errors": [quota]}
    fake.fail = [403]
    assert len(await box.list_unprocessed()) == 2
    fake.fail_body = {"message": "Gmail API has not been used in project 1 or it is disabled"}
    fake.fail = [403]
    box._label_id = None
    with pytest.raises(AuthenticationError, match="disabled"):
        await box.list_unprocessed()


async def test_gmail_without_credentials_explains_how_to_authorize(tmp_path: Path) -> None:
    box = gmail(FakeGmail(), tmp_path / ".env")
    with pytest.raises(AuthenticationError, match=r"GMAIL_CLIENT_ID.*mail auth"):
        await box.list_unprocessed()


async def test_gmail_retries_rate_limits_then_gives_up(fake: FakeGmail, env_file: Path) -> None:
    box = gmail(fake, env_file)
    fake.fail = [429, 503]
    assert len(await box.list_unprocessed()) == 2
    fake.fail = [503, 503, 503]
    box._label_id = None
    with pytest.raises(ProviderUnavailableError, match="HTTP 503"):
        await box.list_unprocessed()


async def test_gmail_sends_replies_in_the_thread(fake: FakeGmail, env_file: Path) -> None:
    box = gmail(fake, env_file)
    sent_id = await box.send(
        OutgoingMail(
            to=["tenders@shipper.example"],
            subject="Re: Tender S-100",
            body_text="Accepted",
            in_reply_to="<new@x>",
            thread_id="thr-g-new",
        )
    )
    assert sent_id == "<CAsent1@mail.gmail.com>"  # Gmail's, not ours: answers point at it
    body = fake.sent[0]
    assert body["threadId"] == "thr-g-new"
    msg = message_from_bytes(base64.urlsafe_b64decode(body["raw"]))
    assert (msg["From"], msg["In-Reply-To"]) == ("dispatch@acme.example", "<new@x>")


async def test_gmail_send_keeps_the_given_id_when_its_own_cannot_be_read(
    fake: FakeGmail, env_file: Path
) -> None:
    box = gmail(fake, env_file)
    fake.sent_lookup_fails = True
    mail = OutgoingMail(to=["c@x"], subject="s", body_text="b", message_id="<ours@acme.example>")
    assert await box.send(mail) == "<ours@acme.example>"  # sent, not an error
    assert len(fake.sent) == 1


# --- IMAP ----------------------------------------------------------------------------


@pytest.fixture
def imap_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAP_USERNAME", "dispatch@acme.example")
    monkeypatch.setenv("IMAP_PASSWORD", "app-password")


def imap(server: FakeImapServer, **options: Any) -> ImapMailbox:
    return ImapMailbox(tenant_id="t", host="imap.example.com", connect=server.connect, **options)


@pytest.fixture
def server() -> FakeImapServer:
    server = FakeImapServer()
    server.add(make_raw("first", message_id="<a@x>", pdf=b"%PDF"))
    server.add(make_raw("second", message_id="<b@x>"))
    return server


@pytest.mark.usefixtures("imap_env")
async def test_imap_lists_without_marking_read_and_flags_processed(
    server: FakeImapServer,
) -> None:
    box = imap(server)
    messages = await box.list_unprocessed()
    assert [m.message_id for m in messages] == ["<a@x>", "<b@x>"]
    assert messages[0].provider_ref == "7:1"
    assert [a.filename for a in messages[0].attachments] == ["tender.pdf"]
    assert all(not m.flags for m in server.folders["INBOX"].values())  # \Seen untouched

    await box.mark_processed(messages[0])
    assert server.folders["INBOX"][1].flags == {"$DispatchProcessed"}
    assert [m.message_id for m in await box.list_unprocessed()] == ["<b@x>"]


@pytest.mark.usefixtures("imap_env")
async def test_imap_moves_to_a_folder_when_asked(server: FakeImapServer) -> None:
    box = imap(server, processed_folder="Processed")
    first = (await box.list_unprocessed())[0]
    await box.mark_processed(first)
    assert list(server.folders["Processed"]) == [1]
    assert [m.message_id for m in await box.list_unprocessed()] == ["<b@x>"]


@pytest.mark.usefixtures("imap_env")
async def test_imap_finds_the_message_again_after_uidvalidity_changes(
    server: FakeImapServer,
) -> None:
    box = imap(server)
    second = (await box.list_unprocessed())[1]
    server.uidvalidity = 8  # the server rebuilt the folder
    await box.mark_processed(second)
    assert server.folders["INBOX"][2].flags == {"$DispatchProcessed"}


@pytest.mark.usefixtures("imap_env")
async def test_imap_without_custom_keywords_needs_a_folder(server: FakeImapServer) -> None:
    server.keywords_allowed = False
    with pytest.raises(CapabilityNotSupportedError, match="processed_folder"):
        await imap(server).list_unprocessed()


async def test_imap_bad_password_and_missing_env(
    server: FakeImapServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMAP_USERNAME", "dispatch@acme.example")
    monkeypatch.delenv("IMAP_PASSWORD", raising=False)
    with pytest.raises(AuthenticationError, match="IMAP_PASSWORD"):
        await imap(server).list_unprocessed()
    monkeypatch.setenv("IMAP_PASSWORD", "wrong")
    with pytest.raises(AuthenticationError, match="login"):
        await imap(server).list_unprocessed()


@pytest.mark.usefixtures("imap_env")
async def test_imap_unreachable_server_is_transient() -> None:
    def refuse() -> Any:
        raise ConnectionRefusedError("connection refused")

    box = ImapMailbox(tenant_id="t", host="imap.example.com", connect=refuse)
    with pytest.raises(ProviderUnavailableError):
        await box.list_unprocessed()


@pytest.mark.usefixtures("imap_env")
async def test_imap_sends_through_smtp(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            self.host = host

        def starttls(self, context: Any) -> None:
            sent.append("starttls")

        def login(self, user: str, password: str) -> None:
            sent.append(("login", user))

        def send_message(self, msg: Any) -> None:
            sent.append(msg)

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    box = ImapMailbox(tenant_id="t", host="imap.example.com", smtp_host="smtp.example.com")
    message_id = await box.send(OutgoingMail(to=["b@example.com"], subject="Hi", body_text="x"))
    assert sent[:2] == ["starttls", ("login", "dispatch@acme.example")]
    assert sent[2]["Message-ID"] == message_id
    with pytest.raises(CapabilityNotSupportedError):
        await imap(FakeImapServer()).send(OutgoingMail(to=["b@x"], subject="s", body_text="b"))


# --- which mail: the whole inbox or one label, from a moment on --------------------------

SINCE = datetime(2026, 12, 1, tzinfo=UTC)


async def test_gmail_reads_the_whole_inbox_or_one_label(fake: FakeGmail, env_file: Path) -> None:
    box = gmail(fake, env_file)
    await box.list_unprocessed(since=SINCE)
    await box.list_unprocessed(since=SINCE, label="Load Tenders")
    after = f"after:{int(SINCE.timestamp())}"
    assert fake.queries == [
        f"in:inbox {after} -label:dispatch-processed",  # senders never label their mail
        f"label:load-tenders {after} -label:dispatch-processed",
    ]
    custom = gmail(fake, env_file, query="in:inbox -category:promotions")
    assert custom.search(since=SINCE, label=None) == f"in:inbox -category:promotions {after}"


async def test_gmail_with_a_label_reads_answers_to_our_mail_without_it(
    fake: FakeGmail, env_file: Path
) -> None:
    fake.labels["Label_dt"] = "dispatch-test"
    fake.add("offer", make_raw("Load 1", message_id="<offer@carrier.example>"),
             labels={"Label_dt"})  # fmt: skip
    fake.add("ours", make_raw("Our counter", message_id="<CAours@mail.gmail.com>"),
             thread="thr-counter", labels={"SENT"})  # fmt: skip
    fake.add("answer", make_raw("Re: Our counter", message_id="<answer@carrier.example>"),
             thread="thr-counter")  # fmt: skip
    fake.add("private", make_raw("Hi", message_id="<private@friend.example>"))
    box = gmail(fake, env_file)

    def read(found: list[MailMessage]) -> set[str]:
        return {m.message_id for m in found}

    labelled = await box.list_unprocessed(since=SINCE, label="dispatch-test")
    assert read(labelled) == {"<offer@carrier.example>"}
    ours = ["<counter.of_1.80500@acme.example>", "<CAours@mail.gmail.com>"]
    found = await box.list_unprocessed(since=SINCE, label="dispatch-test", answers_to=ours)
    assert read(found) == {"<offer@carrier.example>", "<answer@carrier.example>"}  # not ours
    assert fake.queries[-2] == (
        "rfc822msgid:counter.of_1.80500@acme.example OR rfc822msgid:CAours@mail.gmail.com"
    )
    before = len(fake.queries)
    await box.list_unprocessed(since=SINCE, answers_to=ours)  # the whole inbox: one search
    assert len(fake.queries) == before + 1


async def test_gmail_lists_every_id_page_by_page_and_fetches_one(
    fake: FakeGmail, env_file: Path
) -> None:
    box = gmail(fake, env_file)
    await box.mark_processed((await box.list_unprocessed())[0])
    fake.page_size = 1
    assert sorted(await box.list_refs(since=SINCE)) == ["g-new", "g-old"]  # processed too
    assert "-label" not in fake.queries[-1]
    fetched = await box.fetch("g-old")
    assert fetched is not None and fetched.message_id == "<old@x>"
    assert await box.fetch("g-gone") is None


@pytest.mark.usefixtures("imap_env")
async def test_imap_reads_from_a_moment_on(server: FakeImapServer) -> None:
    server.folders["INBOX"][1].internaldate = internaldate(3 * 86400)  # three days ago
    box = imap(server)
    since = datetime.now(UTC) - timedelta(days=1)
    assert [m.message_id for m in await box.list_unprocessed(since=since)] == ["<b@x>"]
    assert ("FETCH", "1,2", "(INTERNALDATE)") in server.commands  # dates first, no bodies
    assert sorted(await box.list_refs(since=since - timedelta(days=7))) == ["7:1", "7:2"]
    fetched = await box.fetch("7:1")
    assert fetched is not None and fetched.message_id == "<a@x>"
    assert await box.fetch("6:1") is None  # from before the folder was rebuilt


@pytest.mark.usefixtures("imap_env")
async def test_imap_label_is_a_folder_and_marks_there(server: FakeImapServer) -> None:
    server.folders["Tenders"] = {}
    server.add(make_raw("labelled", message_id="<t@x>"), folder="Tenders")
    box = imap(server)
    since = datetime.now(UTC) - timedelta(days=1)
    (message,) = await box.list_unprocessed(since=since, label="Tenders")
    assert message.message_id == "<t@x>"
    await box.mark_processed(message)
    assert server.folders["Tenders"][3].flags == {"$DispatchProcessed"}
    assert await box.list_unprocessed(since=since, label="Tenders") == []
