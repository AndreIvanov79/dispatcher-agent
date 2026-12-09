"""The inbound graph, offline: intake routes, loads get a dispatcher, documents and a card."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dispatch.domain import Load
from dispatch.flows.inbound import InboundServices, mail_thread_id
from dispatch.flows.tender_graph import open_flow
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.notify import RecordingNotifier
from dispatch.ports.documents import RenderedDocument
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.ports.storage import LoadQuery
from tests.conftest import fixture_text, make_config, make_email
from tests.integration.test_attachments import make_pdf

DISPATCHERS = [{"name": "Anna", "telegram_id": 1}, {"name": "Boris", "telegram_id": 2}]


def config() -> Any:
    return make_config(dispatchers=DISPATCHERS)


def services(tmp_path: Path, notifier: Any = None) -> InboundServices:
    return InboundServices(
        notifier=notifier or RecordingNotifier(), document_store=LocalDocumentStore(tmp_path)
    )


def tender(message_id: str = "<tender-1@example>") -> MailMessage:
    email = make_email(fixture_text("tender_starred_anon.txt"), message_id=message_id)
    pdf = Attachment(filename="tender.pdf", mime_type="application/pdf", content=make_pdf("x"))
    return email.model_copy(update={"attachments": [pdf]})


async def test_a_tender_becomes_an_assigned_load_with_documents_and_a_card(
    tmp_path: Path,
) -> None:
    svc = services(tmp_path)
    async with open_flow(config(), state_url="memory", offline=True, services=svc) as flow:
        outcome = await flow.process("t1", tender())
        load = await flow.providers.storage.get(outcome.values["load_id"])
    assert outcome.status == "paused"  # the shipper desk waits for an approval
    assert outcome.values["category"] == "load_tender"
    assert outcome.values["intake_source"].startswith("template:")
    assert load.assigned_dispatcher == outcome.values["assigned_dispatcher"] == "Anna"
    assert [d.kind for d in load.documents] == ["tender", "load_sheet"]
    assert (tmp_path / load.documents[1].location).read_bytes().startswith(b"%PDF")
    notifier = svc.notifier
    assert isinstance(notifier, RecordingNotifier)
    assert notifier.sent == [
        (
            "new_load",
            {"load_id": load.id, "category": "load_tender", "sheet": "load_sheet_30100001.pdf"},
        ),
    ]


async def test_dispatchers_take_turns(tmp_path: Path) -> None:
    async with open_flow(
        config(), state_url="memory", offline=True, services=services(tmp_path)
    ) as flow:
        names = []
        for i in range(3):  # three shipments (one resent would stay with its dispatcher)
            email = tender(f"<m{i}@x>")
            email = email.model_copy(
                update={"body_text": email.body_text.replace("30100001", f"3010000{i}")}
            )
            names.append((await flow.process(f"t{i}", email)).values["assigned_dispatcher"])
    assert names == ["Anna", "Boris", "Anna"]


async def test_mail_without_a_load_creates_nothing(tmp_path: Path) -> None:
    svc = services(tmp_path)
    async with open_flow(config(), state_url="memory", offline=True, services=svc) as flow:
        outcome = await flow.process("i1", make_email(fixture_text("invoice_other_anon.txt")))
        assert await flow.providers.storage.find(LoadQuery()) == []
    assert outcome.status == "finished"
    assert outcome.values == {"category": "other", "intake_source": "llm"}
    assert svc.notifier.sent == []  # type: ignore[attr-defined]


async def test_updates_are_announced_once(tmp_path: Path) -> None:
    svc = services(tmp_path)
    email = make_email(fixture_text("load_update_cancel_anon.txt"), message_id="<cancel@x>")
    async with open_flow(config(), state_url="memory", offline=True, services=svc) as flow:
        await flow.process("u1", email)
        await flow.start("u1", email)  # even a forced re-run does not repeat the notice
    sent = svc.notifier.sent  # type: ignore[attr-defined]
    assert [kind for kind, _ in sent] == ["notice"]
    assert sent[0][1].startswith("📨 load update: Tender - BRW1")


async def test_processing_an_email_again_does_not_restart_a_paused_run(tmp_path: Path) -> None:
    svc = services(tmp_path)
    async with open_flow(config(), state_url="memory", offline=True, services=svc) as flow:
        first = await flow.process("t1", tender())
        again = await flow.process("t1", tender())
        loads = await flow.providers.storage.find(LoadQuery())
    assert again.status == "paused"
    assert [a.id for a in again.approvals] == [a.id for a in first.approvals]
    assert len(loads) == 1 and len(svc.notifier.sent) == 1  # type: ignore[attr-defined]


class FlakyNotifier(RecordingNotifier):
    def __init__(self) -> None:
        super().__init__()
        self.failures = 1

    async def new_load(self, load: Load, sheet: RenderedDocument | None, category: str) -> None:
        if self.failures:
            self.failures -= 1
            raise ConnectionError("Telegram is down")
        await super().new_load(load, sheet, category)


async def test_a_crash_resumes_at_the_failed_step(tmp_path: Path) -> None:
    notifier = FlakyNotifier()
    svc = services(tmp_path, notifier)
    async with open_flow(config(), state_url="memory", offline=True, services=svc) as flow:
        with pytest.raises(ConnectionError):
            await flow.process("t1", tender())
        outcome = await flow.process("t1", tender())
        loads = await flow.providers.storage.find(LoadQuery())
    assert outcome.status == "paused"
    assert len(loads) == 1
    assert [kind for kind, _ in notifier.sent] == ["new_load"]
    assert loads[0].assigned_dispatcher == "Anna"  # not reassigned on the retry


def test_one_thread_per_email() -> None:
    assert mail_thread_id("acme", "<a@x>") == mail_thread_id("acme", "<a@x>")
    assert mail_thread_id("acme", "<a@x>") != mail_thread_id("acme", "<b@x>")
    assert mail_thread_id("acme", "<a@x>").startswith("acme:mail:")
