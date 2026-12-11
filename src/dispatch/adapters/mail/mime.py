"""RFC 5322 messages to and from the mail port's models, for every mailbox adapter.

Tenders often arrive as HTML only (TMS exports are tables), so the HTML part is
turned into text with table cells joined by ` | `: models read that reliably.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import formatdate, getaddresses, make_msgid, parseaddr, parsedate_to_datetime
from html.parser import HTMLParser

from dispatch.ports.mail import Attachment, MailMessage, OutgoingMail

MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # Gmail's own limit

BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "thead", "tbody", "section",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "header", "footer",
}  # fmt: skip
CELL_TAGS = {"td", "th"}
SKIP_TAGS = {"script", "style", "head", "title"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[list[str]] = [[]]  # lines of cells
        self.cell: list[str] = []
        self.skip = 0

    def _end_cell(self) -> None:
        text = " ".join("".join(self.cell).split())
        if text:
            self.lines[-1].append(text)
        self.cell = []

    def _end_line(self) -> None:
        self._end_cell()
        if self.lines[-1]:
            self.lines.append([])

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag in CELL_TAGS:
            self._end_cell()
        elif tag in BLOCK_TAGS:
            self._end_line()

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
        elif tag in CELL_TAGS:
            self._end_cell()
        elif tag in BLOCK_TAGS:
            self._end_line()

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.cell.append(data)

    def text(self) -> str:
        self._end_line()
        return "\n".join(" | ".join(cells) for cells in self.lines if cells)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


def _text(part: EmailMessage | None) -> str:
    if part is None:
        return ""
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError):  # unknown or lying charset
        payload = part.get_payload(decode=True)
        content = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else ""
    return content if isinstance(content, str) else ""


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _received(msg: EmailMessage, received_at: datetime | None) -> datetime:
    if received_at is not None:
        return _aware(received_at)
    try:
        return _aware(parsedate_to_datetime(str(msg["Date"])))
    except (TypeError, ValueError):
        return datetime.now(UTC)


def _addresses(msg: EmailMessage, header: str) -> list[str]:
    return [addr.lower() for _, addr in getaddresses(msg.get_all(header, [])) if addr]


def _kind(part: EmailMessage) -> str | None:
    """'attachment', 'inline' (an image shown in the body) or None (not a file)."""
    disposition = part.get_content_disposition()
    if part.get_content_maintype() == "image" and disposition != "attachment":
        # pasted screenshots and signature logos; images.py tells them apart by size
        return "inline"
    if disposition == "attachment" or part.get_filename():
        return "attachment"
    return None


def parse_message(
    raw: bytes,
    *,
    provider_ref: str | None = None,
    thread_id: str | None = None,
    received_at: datetime | None = None,
    max_attachment_bytes: int = MAX_ATTACHMENT_BYTES,
) -> MailMessage:
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    assert isinstance(msg, EmailMessage)
    message_id = str(msg["Message-ID"] or "").strip()
    if not message_id:  # rare, but the key must be stable across polls
        message_id = f"<{hashlib.sha256(raw).hexdigest()[:32]}@no-message-id.invalid>"

    plain = msg.get_body(preferencelist=("plain",))
    html_part = msg.get_body(preferencelist=("html",))
    html = _text(html_part) or None  # type: ignore[arg-type]
    body = _text(plain)  # type: ignore[arg-type]
    if not body.strip() and html:
        body = html_to_text(html)

    attachments = []
    for part in msg.walk():
        kind = None if part.is_multipart() or part in (plain, html_part) else _kind(part)
        if kind is None:
            continue
        content = part.get_payload(decode=True)
        if not isinstance(content, bytes) or len(content) > max_attachment_bytes:
            continue
        attachments.append(
            Attachment(
                filename=part.get_filename() or f"image.{part.get_content_subtype()}"
                if kind == "inline"
                else part.get_filename() or "attachment",
                mime_type=part.get_content_type(),
                content=content,
                inline=kind == "inline",
            )
        )

    name, address = parseaddr(str(msg["From"] or ""))
    return MailMessage(
        message_id=message_id,
        provider_ref=provider_ref,
        thread_id=thread_id,
        sender=address.lower(),
        sender_name=name or None,
        to=_addresses(msg, "To"),
        cc=_addresses(msg, "Cc"),
        subject=str(msg["Subject"] or ""),
        body_text=body,
        body_html=html,
        received_at=_received(msg, received_at),
        attachments=attachments,
        in_reply_to=str(msg["In-Reply-To"] or "").strip() or None,
        references=str(msg["References"] or "").split(),
    )


def build_message(mail: OutgoingMail, *, sender: str) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(mail.to)
    if mail.cc:
        msg["Cc"] = ", ".join(mail.cc)
    msg["Subject"] = mail.subject
    msg["Date"] = formatdate(localtime=False)
    domain = parseaddr(sender)[1].rpartition("@")[2] or None
    msg["Message-ID"] = mail.message_id or make_msgid(domain=domain)
    if mail.in_reply_to:
        msg["In-Reply-To"] = mail.in_reply_to
        msg["References"] = mail.in_reply_to
    msg.set_content(mail.body_text)
    for a in mail.attachments:
        maintype, _, subtype = a.mime_type.partition("/")
        msg.add_attachment(
            a.content,
            maintype=maintype or "application",
            subtype=subtype or "octet-stream",
            filename=a.filename,
        )
    return msg
