"""Attachments as text, so intake and extraction read the tender PDF, not only the email.

PDFs are read with pypdf (the text layer). A scanned PDF has none: it is named in
the text as unread, so a person sees why fields are missing. Reading scans (OCR, or
sending the PDF to a model that reads documents) is a later step.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

from dispatch.ports.mail import Attachment, MailMessage

log = logging.getLogger(__name__)

MAX_PAGES = 10
MAX_CHARS = 30_000  # per document: a tender is 1-3 pages; this bounds the model input
TEXT_TYPES = ("text/plain", "text/csv")


@dataclass(frozen=True)
class DocumentText:
    filename: str
    text: str | None  # None: nothing readable (scan, image, unknown format)
    note: str = ""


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
    return [document_text(a) for a in msg.attachments]


def render_message(msg: MailMessage, docs: list[DocumentText] | None = None) -> str:
    """What intake and extraction read: headers, body, then each attachment."""
    docs = documents(msg) if docs is None else docs
    parts = [
        f"From: {msg.sender}\nSubject: {msg.subject}\nDate: {msg.received_at.isoformat()}",
        msg.body_text,
    ]
    for doc in docs:
        title = f"--- Attachment: {doc.filename}" + (f" ({doc.note})" if doc.note else "")
        parts.append(f"{title} ---\n{doc.text}" if doc.text else f"{title} ---")
    return "\n\n".join(parts)
