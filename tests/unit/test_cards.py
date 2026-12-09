"""Telegram cards say in words what Approve does, and what the shipper will be told."""

from __future__ import annotations

from decimal import Decimal

from dispatch.domain import Load, SourceRef
from dispatch.extraction import run_template_parsers
from dispatch.extraction.mapping import to_load
from dispatch.flows.base import ApprovalRequest
from dispatch.notify import approval_card, load_card
from tests.conftest import fixture_text


def tender(source: SourceRef | None = None) -> Load:
    parsed = run_template_parsers(fixture_text("tender_starred_anon.txt"))
    assert parsed is not None
    load = to_load(parsed[1], tenant_id="t", source=source)
    rates = load.rates.model_copy(update={"buy_rate": Decimal("732")})  # the pricing step
    return load.model_copy(update={"rates": rates})


EMAIL = SourceRef(channel="email", sender="tenders@shipper.example", message_id="<m@x>")


def card(action: str, load: Load | None, boards: tuple[str, ...] = (), **args: object) -> str:
    request = ApprovalRequest(id="a1", action=action, args=dict(args), description="Policy: x")
    return approval_card(request, load, boards)


def test_accepting_shows_the_money_and_the_exact_reply() -> None:
    load = tender(EMAIL)
    text = card("accept_tender", load, load_id=load.id, note="Thank you for the opportunity.")
    assert text.splitlines()[0] == "🔔 <b>Accept tender 30100001?</b>"
    assert "Tender pays $1,000.00 · market carrier rate $732.00 · margin ≈ $268.00" in text
    assert "✉️ Approve emails tenders@shipper.example:" in text
    assert (
        "<i>We accept load tender 30100001 (Baldwinsville, NY → Taunton, MA). "
        "Thank you for the opportunity.</i>"
    ) in text
    assert load.id not in text and "Policy" not in text and "{" not in text


def test_without_a_reply_channel_the_card_says_so() -> None:
    assert "No reply goes out: tell the shipper yourself." in card("accept_tender", tender())
    edi = SourceRef(channel="edi")
    assert "EDI 990" in card("decline_tender", tender(edi), reason="no trucks")


def test_declining_quotes_the_reason() -> None:
    text = card("decline_tender", tender(EMAIL), reason="no capacity that day")
    assert text.startswith("🔔 <b>Decline tender 30100001?</b>")
    assert "<i>We decline load tender 30100001: no capacity that day</i>" in text


def test_posting_names_the_boards_and_the_margin() -> None:
    text = card("post_load", tender(EMAIL), ("dat", "truckstop"), rate=732, comments="Drop trailer")
    assert text.splitlines()[0] == "🔔 <b>Post load 30100001 to load boards (dat, truckstop)?</b>"
    assert "Carriers are offered $732.00 · tender pays $1,000.00 · margin $268.00" in text
    assert "For carriers: <i>Drop trailer</i>" in text
    assert "Post load 30100001 to load boards?" in card("post_load", tender(), rate="732")


def test_messages_and_other_actions_read_as_questions() -> None:
    text = card("send_message", None, channel="sms", address="+15550100", text="On my way")
    assert text == "🔔 <b>Send a sms message to +15550100?</b>\n<i>On my way</i>"
    load = tender()
    other = card("vet_carrier", load, load_id=load.id, mc_number="<b>1</b>")
    assert other.splitlines()[0] == "🔔 <b>Allow vet carrier for 30100001?</b>"
    assert "mc number: &lt;b&gt;1&lt;/b&gt;" in other  # escaped, no raw JSON
    assert card("accept_tender", None).startswith("🔔 <b>Allow accept tender?</b>")


def test_the_load_card_says_dry_van_once() -> None:
    text = load_card(tender(), "load_tender")
    assert "Dry van · $1,000.00" in text and "DRY" not in text
    reefer = tender().model_copy(update={"commodity": "Frozen beer"})
    assert "Dry van · Frozen beer · $1,000.00" in load_card(reefer, "load_tender")
