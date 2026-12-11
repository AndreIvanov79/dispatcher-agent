from __future__ import annotations

from datetime import UTC, datetime

from dispatch.adapters.mail.mime import build_message, html_to_text, parse_message
from dispatch.ports.mail import Attachment, OutgoingMail
from tests.mail_fakes import make_raw


def test_plain_message_with_a_pdf() -> None:
    msg = parse_message(make_raw(pdf=b"%PDF-1.7 tender", logo=True), provider_ref="g1")
    assert msg.message_id == "<s100@shipper.example>"
    assert (msg.sender, msg.sender_name) == ("tenders@shipper.example", "Tenders Desk")
    assert (msg.to, msg.cc) == (["dispatch@acme.example"], ["ops@acme.example"])
    assert msg.body_text.strip() == "Shipment S-100, Boston MA to Newark NJ"
    assert msg.received_at == datetime(2026, 12, 7, 10, 0, tzinfo=UTC)
    assert [(a.filename, a.mime_type, a.inline) for a in msg.attachments] == [
        ("logo.png", "image/png", True),  # shown in the body: images.py decides by size
        ("tender.pdf", "application/pdf", False),
    ]
    assert msg.attachments[1].content == b"%PDF-1.7 tender"
    assert msg.provider_ref == "g1"


def test_html_only_tenders_become_text_with_table_cells() -> None:
    html = """<html><head><style>td{color:red}</style></head><body>
      <p>Please confirm&nbsp;by 3PM</p>
      <table><tr><th>Shipment</th><th>Rate</th></tr>
             <tr><td>S-100</td><td>$2,500.00</td></tr></table>
      <div>Thanks,<br>Tenders &amp; Co</div></body></html>"""
    msg = parse_message(make_raw(body=None, html=html))
    assert msg.body_text.splitlines() == [
        "Please confirm by 3PM",
        "Shipment | Rate",
        "S-100 | $2,500.00",
        "Thanks,",
        "Tenders & Co",
    ]
    assert msg.body_html is not None and "<table>" in msg.body_html


def test_the_plain_part_wins_over_html() -> None:
    msg = parse_message(make_raw(body="plain text", html="<p>html text</p>"))
    assert msg.body_text.strip() == "plain text"


def test_a_missing_message_id_is_stable() -> None:
    raw = make_raw(message_id=None)
    first, second = parse_message(raw), parse_message(raw)
    assert first.message_id == second.message_id
    assert first.message_id.endswith("@no-message-id.invalid>")


def test_provider_time_wins_and_naive_dates_are_utc() -> None:
    received = datetime(2026, 12, 8, 9, 30, tzinfo=UTC)
    assert parse_message(make_raw(), received_at=received).received_at == received
    naive = parse_message(make_raw(date="Mon, 07 Dec 2026 10:00:00 -0000"))
    assert naive.received_at.tzinfo is not None


def test_oversized_attachments_are_dropped() -> None:
    msg = parse_message(make_raw(pdf=b"x" * 2000), max_attachment_bytes=1000)
    assert msg.attachments == []


def test_html_to_text_skips_scripts() -> None:
    assert html_to_text("<script>alert(1)</script><p>a</p><p>b</p>") == "a\nb"


def test_reply_headers_and_attachments_roundtrip() -> None:
    out = OutgoingMail(
        to=["broker@example.com"],
        subject="Re: Tender S-100",
        body_text="Accepted.",
        in_reply_to="<s100@shipper.example>",
        attachments=[Attachment(filename="sheet.pdf", mime_type="application/pdf", content=b"%")],
    )
    msg = build_message(out, sender="Acme <dispatch@acme.example>")
    assert msg["In-Reply-To"] == msg["References"] == "<s100@shipper.example>"
    assert str(msg["Message-ID"]).endswith("@acme.example>")
    parsed = parse_message(msg.as_bytes())
    assert parsed.body_text.strip() == "Accepted."
    assert [a.filename for a in parsed.attachments] == ["sheet.pdf"]
    assert parsed.in_reply_to == "<s100@shipper.example>"
    assert parsed.references == ["<s100@shipper.example>"]


def test_a_stable_message_id_is_sent_as_given() -> None:
    """A resend keeps its Message-ID: answers to either copy find the same load."""
    out = OutgoingMail(to=["c@example.com"], subject="Rate con", body_text="Sign, please.",
                       message_id="<ratecon-ld_1@acme.example>")  # fmt: skip
    msg = build_message(out, sender="dispatch@acme.example")
    assert msg["Message-ID"] == "<ratecon-ld_1@acme.example>"
    assert msg["In-Reply-To"] is None
    parsed = parse_message(msg.as_bytes())
    assert (parsed.in_reply_to, parsed.references) == (None, [])


def test_a_long_thread_lists_every_reference() -> None:
    raw = make_raw(message_id="<r3@carrier.example>")
    head, _, body = raw.partition(b"\n\n")
    extra = b"In-Reply-To: <r2@acme.example>\nReferences: <r1@acme.example>\n <r2@acme.example>\n"
    parsed = parse_message(head + b"\n" + extra + b"\n" + body)
    assert parsed.in_reply_to == "<r2@acme.example>"
    assert parsed.references == ["<r1@acme.example>", "<r2@acme.example>"]
