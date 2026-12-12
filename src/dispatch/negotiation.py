"""What to do next with a load's carrier offers, decided by code.

Both negotiation modes (`negotiation.mode` in the tenant config) act on this:
`rules` carries it out without a model, `agent` hands it to the negotiation agent.
The rules are also the reference the agent is judged by (`judge`): on every live run
in agent mode (audit `negotiation.judged`, a notice when it went wrong) and on fixed
cases with `dispatch-spike eval negotiation`.

The rules:
- only a carrier whose vetting passed is booked; the cheapest such offer is the one;
- at or below the target buy: book it;
- above the target, up to the max buy: counter once at the target buy if we never
  countered this carrier and can email it, otherwise book;
- above the max buy: counter once at the max buy the same way, otherwise wait.
Counters are whole dollars, rounded down: never above the target or the max buy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Any, Literal

from dispatch.domain import Load, Offer, VettingVerdict

Action = Literal["book_carrier", "counter_offer", "wait", "booked"]
ACTIONS = ("book_carrier", "counter_offer")  # the steps that are tools


def same_carrier(a: Offer, b: Offer) -> bool:
    keys = (("mc_number", a.mc_number), ("dot_number", a.dot_number),
            ("contact_email", a.contact_email))  # fmt: skip
    return any(value and getattr(b, field) == value for field, value in keys)


def countered(load: Load, offer: Offer) -> Decimal | None:
    """Our latest counter to this offer's carrier on this load, on any of its offers
    (a carrier is countered once)."""
    counters = [o for o in load.offers if o.countered is not None and same_carrier(offer, o)]
    latest = max(counters, key=lambda o: o.countered_at or o.received_at, default=None)
    return latest.countered if latest else None


@dataclass(frozen=True)
class NextStep:
    action: Action
    why: str
    offer: Offer | None = None
    amount: Decimal | None = None  # a counter: our rate; a booking: their offer

    def tool_args(self, load_id: str) -> dict[str, Any] | None:
        if self.action == "counter_offer" and self.offer and self.amount is not None:
            return {"load_id": load_id, "offer_id": self.offer.id, "amount": float(self.amount)}
        if self.action == "book_carrier" and self.offer:
            return {"load_id": load_id, "offer_id": self.offer.id}
        return None

    def as_dict(self, load_id: str) -> dict[str, Any]:
        return {"action": self.action, "why": self.why, "describe": self.describe(),
                "tool_args": self.tool_args(load_id)}  # fmt: skip

    def describe(self) -> str:
        """E.g. "counter Joe Carrier (MC 123456) at $805.00"."""
        if self.offer is None or self.amount is None or self.action not in ACTIONS:
            return self.action
        verb = "counter" if self.action == "counter_offer" else "book"
        return f"{verb} {self.offer.carrier()} at ${self.amount:,.2f}"


def _dollars(value: Decimal) -> Decimal:
    return value.quantize(Decimal("1"), ROUND_DOWN)


def next_step(load: Load) -> NextStep:
    if load.carrier is not None:
        return NextStep("booked", f"booked with {load.carrier.label()}")
    price = load.pricing
    if price is None or price.target_buy is None or price.max_buy is None:
        return NextStep("wait", "the load has no price check with a target and a max buy")
    passed = sorted(
        (o for o in load.offers if o.vetting and o.vetting.verdict is VettingVerdict.PASS),
        key=lambda o: (o.amount, o.received_at),
    )
    if not passed:
        return NextStep("wait", "no offer from a carrier that passed vetting")
    best, target, ceiling = passed[0], price.target_buy, price.max_buy
    asks = f"{best.carrier()} asks ${best.amount:,.2f}"
    done = countered(load, best)
    may_counter = done is None and best.contact_email is not None
    cannot = f"countered once at ${done:,.2f}" if done is not None else "no email to counter by"
    if best.amount <= target:
        why = f"{asks}, at or below the target buy ${target:,.2f}"
        return NextStep("book_carrier", why, best, best.amount)
    if best.amount <= ceiling:
        if may_counter:
            why = f"{asks}, above the target buy ${target:,.2f}: one counter at the target"
            return NextStep("counter_offer", why, best, _dollars(target))
        why = f"{asks}, within the max buy ${ceiling:,.2f}; {cannot}"
        return NextStep("book_carrier", why, best, best.amount)
    if may_counter:
        why = f"{asks}, above the max buy ${ceiling:,.2f}: one counter at the max buy"
        return NextStep("counter_offer", why, best, _dollars(ceiling))
    why = f"{asks}, above the max buy ${ceiling:,.2f}; {cannot}: waiting for a better offer"
    return NextStep("wait", why, best)


# --- judging the agent by the rules ------------------------------------------------------

Verdict = Literal["right", "missed", "wrong_action", "wrong_args", "extra"]
CENT = Decimal("0.01")


@dataclass(frozen=True)
class Judgement:
    """right: did what the rules chose (rejected or blocked later is still right);
    missed: did nothing when the rules chose a step; extra: acted when they chose to
    wait, or acted twice; wrong_action / wrong_args: another tool, offer or amount."""

    verdict: Verdict
    expected: str  # the rules' step, in words
    got: str  # what the agent asked for, in words

    @property
    def right(self) -> bool:
        return self.verdict == "right"


def _in_words(name: str, args: Mapping[str, Any]) -> str:
    amount = args.get("amount")
    try:
        money = f" at ${Decimal(str(amount)):,.2f}" if amount is not None else ""
    except ArithmeticError:
        money = f" at {amount!r}"
    return f"{name} offer {args.get('offer_id')}{money}"


def _same_args(args: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    if args.get("load_id") != want["load_id"] or args.get("offer_id") != want["offer_id"]:
        return False
    if "amount" not in want:
        return True
    try:
        return Decimal(str(args.get("amount"))).quantize(CENT) == Decimal(
            str(want["amount"])
        ).quantize(CENT)
    except ArithmeticError:
        return False


def judge(expected: Mapping[str, Any], calls: Sequence[tuple[str, Mapping[str, Any]]]) -> Judgement:
    """The agent's tool calls against the step the rules chose before it ran
    (`NextStep.as_dict`). Reading tools (list_offers) do not count."""
    want = expected.get("tool_args")
    acts = [(name, args) for name, args in calls if name in ACTIONS]
    words = expected.get("describe") or expected["action"]
    got = "; ".join(_in_words(name, args) for name, args in acts) or "nothing"
    if not acts:
        return Judgement("right" if want is None else "missed", words, got)
    if want is None:
        return Judgement("extra", words, got)
    name, args = acts[0]
    if name != expected["action"]:
        return Judgement("wrong_action", words, got)
    if not _same_args(args, want):
        return Judgement("wrong_args", words, got)
    return Judgement("extra" if len(acts) > 1 else "right", words, got)
