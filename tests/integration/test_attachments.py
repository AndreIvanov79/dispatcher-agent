"""Tenders that arrive as PDF attachments."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fpdf import FPDF

from dispatch.extraction import ExtractedLoad
from dispatch.extraction.attachments import MAX_CHARS, document_text, render_message
from dispatch.flows import tender
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.registry import build_providers
from tests.conftest import fixture_text, make_config


def make_pdf(text: str | None) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=9)
    if text:
        pdf.multi_cell(0, 4, text)
    return bytes(pdf.output())


def pdf(name: str, content: bytes) -> Attachment:
    return Attachment(filename=name, mime_type="application/pdf", content=content)


def email_with(
    *attachments: Attachment, body: str = "Please see the attached tender."
) -> MailMessage:
    return MailMessage(
        message_id="<pdf-tender@example>",
        sender="tenders@example-brewing.example",
        subject="Tender attached",
        body_text=body,
        received_at=datetime(2025, 3, 27, 18, 58, tzinfo=UTC),
        attachments=list(attachments),
    )


def test_pdf_text_is_read() -> None:
    doc = document_text(pdf("tender.pdf", make_pdf(fixture_text("tender_starred_anon.txt"))))
    assert doc.text is not None and "ORIGINAL LOAD TENDER" in doc.text
    assert doc.note == ""


def test_scans_broken_files_and_images_are_named_not_read() -> None:
    assert "scanned" in document_text(pdf("scan.pdf", make_pdf(None))).note
    assert "unreadable" in document_text(pdf("bad.pdf", b"%PDF-1.4 garbage")).note
    image = Attachment(filename="photo.jpg", mime_type="image/jpeg", content=b"\xff\xd8")
    assert document_text(image).text is None


def test_long_documents_are_truncated() -> None:
    text = Attachment(filename="a.txt", mime_type="text/plain", content=b"x" * (MAX_CHARS + 5))
    doc = document_text(text)
    assert doc.text is not None and len(doc.text) == MAX_CHARS
    assert "truncated" in doc.note


def test_the_model_reads_the_body_and_every_attachment() -> None:
    msg = email_with(pdf("tender.pdf", make_pdf("Shipment 777")), pdf("scan.pdf", make_pdf(None)))
    text = render_message(msg)
    assert text.startswith("From: tenders@example-brewing.example\nSubject: Tender attached")
    assert "--- Attachment: tender.pdf ---\nShipment 777" in text
    assert "--- Attachment: scan.pdf (scanned PDF without a text layer: not read) ---" in text


async def test_a_known_template_inside_a_pdf_needs_no_model() -> None:
    config = make_config()
    ctx = tender.TenderContext(config, build_providers(config))
    attachment = pdf("tender.pdf", make_pdf(fixture_text("tender_starred_anon.txt")))

    async def no_llm(text: str) -> ExtractedLoad:
        raise AssertionError("the template parser should have handled it")

    result = await tender.extract(ctx, email_with(attachment), no_llm)
    assert result["extraction_source"].startswith("template:")
    load = await ctx.providers.storage.get(result["load_id"])
    assert load.refs.shipment_id == "30100001"


async def test_an_unknown_pdf_goes_to_the_model_with_its_text() -> None:
    config = make_config()
    ctx = tender.TenderContext(config, build_providers(config))
    seen: list[str] = []

    async def llm(text: str) -> ExtractedLoad:
        seen.append(text)
        raise RuntimeError("stop here")

    attachment = pdf("load.pdf", make_pdf("Load NW-1 Fresno CA to Phoenix AZ"))
    with pytest.raises(RuntimeError, match="stop here"):
        await tender.extract(ctx, email_with(attachment), llm)
    assert "Load NW-1 Fresno CA to Phoenix AZ" in seen[0]
