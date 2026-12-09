"""What intake and extraction read: the email, its documents and its images.

PDFs are read with pypdf (the text layer). Images (screenshots, photos, and scanned
PDFs, which have no text layer) are read one of two ways:

    the model reads them   reads_images: true (qwen3.6-plus, Claude, GPT, Gemini...)
                           the images go with the request; the text says where
    local OCR              text-only models: the recognized text goes into the text

and when neither is available they are named as unread, so a person sees why fields
are missing.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dispatch.config import OcrSettings
from dispatch.extraction.images import ImagePart, message_images
from dispatch.ports.mail import Attachment, MailMessage

if TYPE_CHECKING:
    from dispatch.extraction.ocr import OcrEngine

log = logging.getLogger(__name__)

MAX_PAGES = 10
MAX_CHARS = 30_000  # per document: a tender is 1-3 pages; this bounds the model input
TEXT_TYPES = ("text/plain", "text/csv")
LITTLE_TEXT = 400  # characters: below this, intake looks at the images too


@dataclass(frozen=True)
class DocumentText:
    filename: str
    text: str | None  # None: nothing readable (scan, image, unknown format)
    note: str = ""


@dataclass(frozen=True)
class ModelInput:
    """Text plus the images that go with it, for a model that reads images."""

    text: str
    images: tuple[ImagePart, ...] = ()


def pdf_text(content: bytes, *, max_pages: int = MAX_PAGES) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    if reader.is_encrypted:
        reader.decrypt("")  # most "encrypted" PDFs only restrict printing
    pages = [page.extract_text() or "" for page in reader.pages[:max_pages]]
    return "\n\n".join(p.strip() for p in pages if p.strip())


def document_text(attachment: Attachment) -> DocumentText:
    name, kind = attachment.filename, attachment.mime_type.lower()
    is_pdf = kind == "application/pdf" or name.lower().endswith(".pdf")
    try:
        if is_pdf:
            text = pdf_text(attachment.content)
            if not text:
                return DocumentText(name, None, "scanned PDF without a text layer: not read")
        elif kind in TEXT_TYPES:
            text = attachment.content.decode("utf-8", "replace")
        else:
            return DocumentText(name, None, f"{kind}: not read")
    except Exception as exc:  # a broken attachment must not stop the email
        log.warning("cannot read attachment %s: %s", name, exc)
        return DocumentText(name, None, f"unreadable ({type(exc).__name__})")
    if len(text) > MAX_CHARS:
        return DocumentText(name, text[:MAX_CHARS], f"truncated to {MAX_CHARS} characters")
    return DocumentText(name, text)


def documents(msg: MailMessage) -> list[DocumentText]:
    """Attached documents; images shown in the body are not documents."""
    return [document_text(a) for a in msg.attachments if not a.inline]


def _image_section(
    filename: str,
    parts: Sequence[ImagePart],
    ocr_text: dict[str, str] | None,
    *,
    inline: bool,
    unread: bool,
) -> str:
    pages = [p.page for p in parts if p.page]
    what = (
        f"Scanned PDF: {filename}, page(s) {', '.join(map(str, pages))}"
        if pages
        else f"{'Image in the email body' if inline else 'Image'}: {filename}"
    )
    if unread:
        return f"--- {what} (not read: no image-reading model or OCR engine) ---"
    if ocr_text is None:
        return f"--- {what} (attached as an image) ---"
    text = "\n\n".join(ocr_text.get(p.label, "") for p in parts).strip()
    return (
        f"--- {what} (text recognized by OCR; the layout may be lost) ---\n"
        f"{text or '(no text recognized)'}"
    )


def render_message(
    msg: MailMessage,
    docs: list[DocumentText] | None = None,
    *,
    images: Sequence[ImagePart] = (),
    ocr_text: dict[str, str] | None = None,
    unread: bool = False,
) -> str:
    """Headers, body, then each attachment. `images` are read either by the model
    (named here, sent alongside) or by OCR (`ocr_text`, by image label), or `unread`."""
    docs = documents(msg) if docs is None else docs
    by_file: dict[str, list[ImagePart]] = {}
    for part in images:
        by_file.setdefault(part.filename, []).append(part)
    parts = [
        f"From: {msg.sender}\nSubject: {msg.subject}\nDate: {msg.received_at.isoformat()}",
        msg.body_text,
    ]
    for doc in docs:
        if not doc.text and doc.filename in by_file:
            found = by_file.pop(doc.filename)
            parts.append(_image_section(doc.filename, found, ocr_text, inline=False, unread=unread))
            continue
        title = f"--- Attachment: {doc.filename}" + (f" ({doc.note})" if doc.note else "")
        parts.append(f"{title} ---\n{doc.text}" if doc.text else f"{title} ---")
    for filename, found in by_file.items():  # images pasted into the body
        parts.append(_image_section(filename, found, ocr_text, inline=True, unread=unread))
    return "\n\n".join(parts)


def reads_images(llm: object) -> bool:
    """Whether an agent callable's model takes images (StructuredAgent says so; plain
    callables such as test fakes read text only)."""
    return bool(getattr(llm, "reads_images", False))


async def model_input(
    msg: MailMessage,
    *,
    reads_images: bool,
    ocr: OcrEngine | OcrSettings | None,
    only_if_little_text: bool = False,
) -> str | ModelInput:
    """What a model gets for this email: plain text, or text plus images.

    `only_if_little_text` (intake): images are looked at only when the email itself
    says almost nothing, as with a forwarded screenshot; sorting needs no more.
    """
    docs = documents(msg)
    text_size = len(msg.body_text.strip()) + sum(len(d.text or "") for d in docs)
    if only_if_little_text and text_size >= LITTLE_TEXT:
        return render_message(msg, docs)
    images = await asyncio.to_thread(message_images, msg)
    if not images:
        return render_message(msg, docs)
    if reads_images:
        return ModelInput(render_message(msg, docs, images=images), tuple(images))
    if isinstance(ocr, OcrSettings):  # load the engine only when an image needs it
        from dispatch.extraction.ocr import ocr_engine

        ocr = ocr_engine(ocr)
    if ocr is None:  # named as unread; the model works with the rest
        return render_message(msg, docs, images=images, unread=True)
    engine = ocr
    texts = await asyncio.to_thread(lambda: {p.label: engine.read(p.data) for p in images})
    return render_message(msg, docs, images=images, ocr_text=texts)
