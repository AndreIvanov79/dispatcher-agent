"""Load sheet PDF and the document store."""

from __future__ import annotations

from pathlib import Path

import pytest

from dispatch.adapters.documents.pdf import PdfDocuments, latin1
from dispatch.domain import Load
from dispatch.extraction import run_template_parsers, to_load
from dispatch.extraction.attachments import pdf_text
from dispatch.infra.document_store import LocalDocumentStore, safe_name
from dispatch.ports.base import CapabilityNotSupportedError
from tests.conftest import fixture_text

COMPANY = {"name": "Acme Freight LLC", "contact": "(555) 010-0100", "mc_number": "MC 000000"}


def tender_load() -> Load:
    parsed = run_template_parsers(fixture_text("tender_starred_anon.txt"))
    assert parsed is not None
    return to_load(parsed[1], tenant_id="t", source=None)


async def test_the_load_sheet_carries_what_a_dispatcher_books_with() -> None:
    load = tender_load().model_copy(
        update={
            "assigned_dispatcher": "Anna",
            "customer_name": "Example Brewing — North “East” Division with a very long name",
            "low_confidence_fields": ["weight_lbs"],
        }
    )
    doc = await PdfDocuments(tenant_id="t", company=COMPANY).render("load_sheet", load)
    assert (doc.filename, doc.mime_type) == ("load_sheet_30100001.pdf", "application/pdf")
    text = pdf_text(doc.content)
    for expected in (
        "Acme Freight LLC",
        "LOAD SHEET",
        "Shipment 30100001",
        "Baldwinsville, NY -> Taunton, MA",
        "Mon 03/31/2025 07:00",
        "Taunton, MA 02780",
        "Anna",
        "$1,000.00",
        "Check before booking: weight_lbs",
        load.id,
    ):
        assert expected in text, expected
    assert "Example Brewing - North" in text  # unicode punctuation survives as Latin-1


async def test_other_documents_are_not_available_yet() -> None:
    with pytest.raises(CapabilityNotSupportedError):
        await PdfDocuments(tenant_id="t").render("invoice", tender_load())


def test_latin1_replaces_what_the_font_cannot_draw() -> None:
    assert latin1("A → B — “ok” 日本") == 'A -> B - "ok" ??'


async def test_the_store_keeps_files_per_load_and_never_overwrites(tmp_path: Path) -> None:
    store = LocalDocumentStore(tmp_path)
    first = await store.put("t", "ld_1", kind="load_sheet", filename="sheet.pdf",
                            mime_type="application/pdf", content=b"v1")  # fmt: skip
    second = await store.put("t", "ld_1", kind="load_sheet", filename="sheet.pdf",
                             mime_type="application/pdf", content=b"v2")  # fmt: skip
    assert first.location != second.location
    assert first.location.startswith("t/ld_1/sheet-")
    assert await store.get(first) == b"v1" and await store.get(second) == b"v2"
    assert (first.size, len(first.sha256)) == (2, 64)


async def test_the_store_refuses_paths_outside_it(tmp_path: Path) -> None:
    store = LocalDocumentStore(tmp_path / "docs")
    ref = await store.put("t", "ld_1", kind="tender", filename="../../etc/passwd",
                          mime_type="text/plain", content=b"x")  # fmt: skip
    assert ref.location.startswith("t/ld_1/passwd-")
    with pytest.raises(ValueError, match="outside"):
        await store.get(ref.model_copy(update={"location": "../../secret"}))
    assert safe_name("tender (1).PDF") == "tender_1_.PDF"
