"""Telegram cards say in words what Approve does, and what the shipper will be told."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from dispatch.domain import (
    LaneHistory,
    Load,
    LoadPosting,
    MarketView,
    Miles,
    PricingSettings,
    SourceRef,
)
from dispatch.domain.pricing import recommend
from dispatch.extraction import run_template_parsers
from dispatch.extraction.mapping import to_load
from dispatch.flows.base import ApprovalRequest
from dispatch.notify import approval_card, deadline_card, load_card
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


def priced(load: Load) -> Load:
    price = recommend(
        sell_rate=Decimal(1000),
        market=MarketView(provider="mock", low=Decimal(659), avg=Decimal(732), high=Decimal(820)),
        miles=Miles(miles=305, source="osrm"),
        history=LaneHistory(days=90),
        settings=PricingSettings(),
    )
    return load.model_copy(update={"pricing": price})


def test_the_tender_card_shows_the_price_check() -> None:
    load = priced(tender(EMAIL))
    text = card("accept_tender", load, load_id=load.id)
    assert "Tender pays $1,000.00 · 305 mi · $3.28/mi" in text
    assert "Carrier ≈ $732.00 (market $659.00–$820.00) · margin ≈ $268.00 (26.8%)" in text
    assert "Target buy $732.00 · max buy $805.00" in text
    assert "💡 Price check: accept: margin 26.8% at the expected carrier cost $732" in text
    assert "Price check: accept" in card("decline_tender", load, reason="no trucks")


def test_posting_above_the_max_buy_is_flagged() -> None:
    load = priced(tender())
    text = card("post_load", load, rate=900)
    assert "Price check: target $732.00 · max buy $805.00" in text
    assert "⚠️ The offer is above the max buy." in text
    assert "above the max buy" not in card("post_load", load, rate=780)


def test_deadline_cards_say_what_to_do() -> None:
    load = priced(tender())
    due = load.response_required_by
    assert due is not None
    soon = deadline_card(load, due - timedelta(minutes=95), overdue=False, run="again")
    lines = soon.splitlines()
    assert lines[0].startswith("⏰ <b>Tender 30100001: respond by ") and "(in 1 h 35 min)" in soon
    assert "💡 Price check: accept" in lines[2]
    assert (
        lines[-1]
        == "Nobody has decided it: “Decide again” has the desk look at it with a fresh price."
    )
    late = deadline_card(load, due + timedelta(minutes=1), overdue=True, run="stopped")
    assert late.splitlines()[0] == "⌛ <b>Tender 30100001: the response deadline passed</b>"
    assert late.splitlines()[-1] == "Its run stopped on an error: it needs a person."


def test_changing_and_removing_postings_read_as_questions() -> None:
    posting = LoadPosting(load_id="x", board="dat", posting_id="dat-7", rate=Decimal(732))
    load = priced(tender()).model_copy(update={"postings": [posting]})
    text = card("update_posting", load, load_id=load.id, rate=850)
    assert text.splitlines()[0] == "🔔 <b>Change the posted rate of load 30100001 to $850.00?</b>"
    assert "Live now: dat dat-7 at $732.00" in text
    assert "Carriers are offered $850.00 · tender pays $1,000.00 · margin $150.00" in text
    assert "⚠️ The offer is above the max buy." in text
    gone = card("remove_postings", load, load_id=load.id)
    assert gone.splitlines()[0] == "🔔 <b>Take load 30100001 off the load boards?</b>"
    assert "Comes down: dat dat-7 at $732.00" in gone
