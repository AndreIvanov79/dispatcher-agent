"""Images in an email: which are read, how they are prepared, OCR rows."""

from __future__ import annotations

import io
from datetime import UTC, datetime

from PIL import Image

from dispatch.extraction.images import MAX_PIXELS, MAX_SIDE, message_images, normalize_image
from dispatch.extraction.ocr import rows
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.testing.documents import blocks, scanned_pdf, text_image


def png(width: int, height: int, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (width, height), "white").save(buf, "PNG")
    return buf.getvalue()


def email(*attachments: Attachment) -> MailMessage:
    return MailMessage(
        message_id="<m@x>",
        sender="a@b.example",
        subject="",
        body_text="",
        received_at=datetime(2026, 12, 1, tzinfo=UTC),
        attachments=list(attachments),
    )


def att(name: str, content: bytes, mime: str = "image/png", inline: bool = False) -> Attachment:
    return Attachment(filename=name, mime_type=mime, content=content, inline=inline)


def test_images_become_bounded_jpegs() -> None:
    found = normalize_image(png(5000, 1200, "RGBA"))
    assert found is not None
    data, width, height = found
    assert data[:2] == b"\xff\xd8"  # JPEG: transparency flattened
    assert max(width, height) <= MAX_SIDE and width * height <= MAX_PIXELS
    assert abs(width / height - 5000 / 1200) < 0.01  # aspect kept
    assert normalize_image(png(40, 40)) is None  # an icon
    assert normalize_image(b"not an image") is None


def test_which_images_are_read() -> None:
    msg = email(
        att("logo.png", png(200, 60), inline=True),  # signature logo: skipped
        att("pasted.png", png(800, 1400), inline=True),  # pasted screenshot: read
        att("photo.jpg", png(1000, 800), mime="image/jpeg"),
        att("notes.txt", b"hello", mime="text/plain"),
    )
    assert [p.filename for p in message_images(msg)] == ["pasted.png", "photo.jpg"]
    many = email(*(att(f"{i}.png", png(300, 300)) for i in range(12)))
    assert len(message_images(many, max_images=8)) == 8


def test_scanned_pdfs_are_rendered_page_by_page_text_pdfs_are_not() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.cell(text="Shipment 30100001")
    text_pdf = bytes(pdf.output())
    msg = email(
        att("scan.pdf", scanned_pdf("Shipment 30100001\nPickup Denver"), "application/pdf"),
        att("text.pdf", text_pdf, "application/pdf"),
    )
    (page,) = message_images(msg)
    assert (page.filename, page.page, page.label) == ("scan.pdf", 1, "scan.pdf, page 1")
    assert page.width > 500


def test_ocr_boxes_are_put_back_into_rows() -> None:
    def box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    boxes = [
        box(300, 52, 400, 70),  # same row as "Stop Type", further right
        box(10, 10, 220, 30),  # a line of prose: one box
        box(10, 50, 120, 72),
        box(125, 51, 200, 71),  # a cell right next to the first one
    ]
    texts = ["DRY", "Shipment ID: 30100001", "Stop Type", "Commodity"]
    assert rows(boxes, texts) == "Shipment ID: 30100001\nStop Type | Commodity | DRY"


def test_flattened_tables_are_drawn_as_grids() -> None:
    text = (
        "Tender\n*Shipment ID* *Pymt Ref. #* *Same\nDay Beer*\n*30100001* *030100001* *N*\n*Memo*"
    )
    assert blocks(text) == [
        "Tender",
        (["Shipment ID", "Pymt Ref. #", "Same Day Beer"], ["30100001", "030100001", "N"]),
        "Memo",
    ]


def test_text_image_draws_every_line() -> None:
    with Image.open(io.BytesIO(text_image("a\nb\nc"))) as image:
        assert image.height > 3 * 20
