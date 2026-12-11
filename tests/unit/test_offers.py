"""Reading a carrier's offer and a dispatcher's /offer, without a model."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from dispatch.domain import Offer
from dispatch.offers import (
    OFFER_USAGE,
    new_text,
    offer_id,
    parse_offer_command,
    read_by_template,
)


def test_an_mc_and_one_amount_make_an_offer() -> None:
    found = read_by_template("Re: load 30100001\nWe can do it for $1,900. MC# 123456, Joe")
    assert found is not None and found.is_offer
    assert (found.amount_usd, found.mc_number, found.dot_number) == (1900.0, "123456", None)


@pytest.mark.parametrize(
    ("text", "amount", "mc", "dot"),
    [
        ("$2100.50 all in, USDOT 1234567", 2100.5, None, "1234567"),
        ("MC 000123 / DOT: 7654321 -> $ 1850", 1850.0, "000123", "7654321"),
        ("mc number 99887766 rate $12,400", 12400.0, "99887766", None),
    ],
)
def test_amount_and_numbers_as_carriers_write_them(
    text: str, amount: float, mc: str | None, dot: str | None
) -> None:
    found = read_by_template(text)
    assert found is not None
    assert (found.amount_usd, found.mc_number, found.dot_number) == (amount, mc, dot)


@pytest.mark.parametrize(
    "text",
    [
        "We can do it for $1,900 or $2,000 with a team. MC 123456",  # two prices
        "We can do it for $1,900",  # no MC, no DOT: a model reads it, nobody can vet it
        "MC 123456 and MC 654321 both can do $1,900",  # two carriers
        "Rates around $2.10/mile, MC 123456",  # per mile, not all-in
        "MC 123456, call me",  # no price
    ],
)
def test_anything_less_clear_is_left_to_the_model(text: str) -> None:
    assert read_by_template(text) is None


def test_our_own_mc_is_never_the_carriers() -> None:
    text = "Yes, $1,900 works.\nAcme Freight, MC 000000 (our posting)"
    assert read_by_template(text, ours=["MC-000000"]) is None
    found = read_by_template(text + "\nThey: MC 123456", ours=["000000"])
    assert found is not None and found.mc_number == "123456"


def test_the_quoted_history_is_not_the_reply() -> None:
    reply = "\n".join(
        [
            "Hi, $1,900 and it's ours. MC 123456",
            "",
            "On Mon, Dec 7, 2026 at 9:00 AM Acme Freight <dispatch@acme-freight.example> wrote:",
            "> Load 30100001 TAUNTON, MA -> NEW YORK, NY, $1,000 all in",
        ]
    )
    assert new_text(reply) == "Hi, $1,900 and it's ours. MC 123456\n"
    outlook = "Can do $1,950\n\nFrom: Acme Freight\nSent: Monday\nposted at $1,000"
    assert new_text(outlook).strip() == "Can do $1,950"
    assert new_text(">quoted only\nmine") == "mine"


def test_the_same_source_gives_the_same_offer_id() -> None:
    assert offer_id("<a@x>") == offer_id("<a@x>") != offer_id("<b@x>")


def test_offer_command() -> None:
    assert parse_offer_command("/offer 30100001 MC123456 2100") == (
        "30100001", "123456", None, Decimal(2100), None
    )  # fmt: skip
    assert parse_offer_command("/offer@bot #30100001 DOT1234567 $2,100.50 Ops@Carrier.example") == (
        "#30100001", None, "1234567", Decimal("2100.50"), "ops@carrier.example"
    )  # fmt: skip


@pytest.mark.parametrize(
    "text",
    ["/offer", "/offer 30100001 2100", "/offer 30100001 MC123456", "/offer 1 MC123456 -5"],
)
def test_offer_command_needs_a_load_a_carrier_and_a_price(text: str) -> None:
    with pytest.raises(ValueError, match="Usage"):
        parse_offer_command(text)


def test_offer_command_names_what_it_did_not_understand() -> None:
    with pytest.raises(ValueError, match="Not understood: tomorrow") as caught:
        parse_offer_command("/offer 30100001 MC123456 2100 tomorrow")
    assert OFFER_USAGE in str(caught.value)


def test_how_an_offer_names_its_carrier() -> None:
    def offer(**fields: object) -> Offer:
        base: dict[str, object] = {"load_id": "ld_1", "party_name": "Swift Haul LLC",
                                   "amount": Decimal(1900), "channel": "email",
                                   "received_at": datetime(2026, 12, 7, tzinfo=UTC)}  # fmt: skip
        return Offer.model_validate(base | fields)

    assert offer(mc_number="123456").carrier() == "Swift Haul LLC (MC 123456)"
    assert offer(mc_number="1", dot_number="2").carrier() == "Swift Haul LLC (MC 1, DOT 2)"
    assert offer(party_name="MC 123456", mc_number="123456").carrier() == "MC 123456"
    assert offer().carrier() == "Swift Haul LLC"
    with pytest.raises(ValueError):
        offer(amount=Decimal(0))
