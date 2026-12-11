"""Price recommendation for a brokered tender: what we can pay a carrier, and whether
the tender is worth taking. Deterministic, no model: the same facts give the same answer.

    expected carrier cost  the market average; when we booked the lane ourselves at
                           least `min_history` times lately, the mean of the market
                           average and our median buy rate
    target buy             the expected cost, but no more than leaves the target margin
                           (sell × (1 − target margin))
    max buy                target × (1 + max over target), but never past the minimum
                           margin (sell × (1 − min margin))
    accept                 the margin at the expected cost reaches the target margin
    decline                even the lowest carrier cost seen (the market low) leaves less
                           than the minimum margin
    review                 anything between, or a fact is missing (no tender rate, no
                           market rate and no history of our own)

Margins are a share of the sell rate (what the shipper pays). Amounts are whole dollars.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from statistics import median
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from dispatch.domain.models import Load

PriceDecision = Literal["accept", "decline", "review"]
HUNDRED = Decimal(100)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PricingSettings(_Model):
    """The tenant's pricing rules (`pricing:` in the config). The defaults are
    placeholders: the company sets its own margins."""

    target_margin_pct: Decimal = Field(
        default=Decimal(15), ge=0, lt=100, description="Margin we aim for, % of the sell rate"
    )
    min_margin_pct: Decimal = Field(
        default=Decimal(8), ge=0, lt=100, description="Below this margin a tender is declined"
    )
    max_over_target_pct: Decimal = Field(
        default=Decimal(10), ge=0, description="How far above the target buy we may go"
    )
    history_days: int = Field(default=90, ge=1, description="Own loads this recent count")
    min_history: int = Field(
        default=3, ge=1, description="Own bookings on the lane before they weigh in"
    )

    @model_validator(mode="after")
    def _ordered(self) -> PricingSettings:
        if self.min_margin_pct > self.target_margin_pct:
            raise ValueError("pricing: min_margin_pct is above target_margin_pct")
        return self


class Miles(_Model):
    miles: int = Field(ge=0)
    source: str  # the mileage provider, or the rate provider's own miles
    estimated: bool = False  # straight line × circuity: routing was unreachable


class MarketView(_Model):
    provider: str
    low: Decimal
    avg: Decimal
    high: Decimal
    sample_size: int | None = None


class LaneHistory(_Model):
    """What we paid carriers on loads like this one (same states, same equipment)."""

    days: int
    loads: int = 0
    median: Decimal | None = None
    low: Decimal | None = None
    high: Decimal | None = None


class PriceRecommendation(_Model):
    decision: PriceDecision
    reasons: list[str] = Field(default_factory=list)
    sell_rate: Decimal | None = None  # what the shipper pays
    miles: Miles | None = None
    market: MarketView | None = None
    history: LaneHistory
    expected_cost: Decimal | None = None  # what a carrier is expected to take
    target_buy: Decimal | None = None
    max_buy: Decimal | None = None
    margin: Decimal | None = None  # sell rate − expected cost
    margin_pct: Decimal | None = None  # of the sell rate
    priced_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    def per_mile(self, amount: Decimal | None) -> Decimal | None:
        if amount is None or self.miles is None or self.miles.miles <= 0:
            return None
        return (amount / self.miles.miles).quantize(Decimal("0.01"), ROUND_HALF_UP)


def dollars(value: Decimal) -> Decimal:
    return value.quantize(Decimal(1), ROUND_HALF_UP)


def pct(part: Decimal, whole: Decimal) -> Decimal:
    return (part / whole * HUNDRED).quantize(Decimal("0.1"), ROUND_HALF_UP)


def same_lane(a: Load, b: Load) -> bool:
    """Loads on the same lane for history: direction, equipment, origin and
    destination states."""
    ao, ad, bo, bd = a.origin, a.destination, b.origin, b.destination
    if not (ao and ad and bo and bd) or a.equipment is None:
        return False
    return (
        a.direction is b.direction
        and a.equipment is b.equipment
        and ao.facility.address.state == bo.facility.address.state
        and ad.facility.address.state == bd.facility.address.state
    )


def history_of(rates: list[Decimal], days: int) -> LaneHistory:
    if not rates:
        return LaneHistory(days=days)
    return LaneHistory(
        days=days,
        loads=len(rates),
        median=dollars(Decimal(median(rates))),
        low=min(rates),
        high=max(rates),
    )


def _expected_cost(
    market: MarketView | None, history: LaneHistory, settings: PricingSettings
) -> tuple[Decimal | None, str | None]:
    own = history.median if history.loads >= settings.min_history else None
    if market is not None and own is not None:
        return dollars((market.avg + own) / 2), (
            f"carrier cost: mean of the market average ${market.avg:,.0f} and our median "
            f"${own:,.0f} over {history.loads} loads in {history.days} days"
        )
    if market is not None:
        return market.avg, None
    if history.median is not None:
        return history.median, (
            f"no market rate: our median over {history.loads} load(s) in {history.days} days"
        )
    return None, None


def recommend(
    *,
    sell_rate: Decimal | None,
    market: MarketView | None,
    miles: Miles | None,
    history: LaneHistory,
    settings: PricingSettings,
    missing: str | None = None,
) -> PriceRecommendation:
    """The recommendation from facts gathered elsewhere. `missing`: why the load
    could not be priced at all (e.g. it has no origin)."""
    reasons: list[str] = []
    expected, note = _expected_cost(market, history, settings)
    if note:
        reasons.append(note)
    if miles is not None and miles.estimated:
        reasons.append(f"{miles.miles} miles is a straight-line estimate: routing was down")

    target = max_buy = margin = margin_pct = None
    if expected is not None:
        target = expected
        if sell_rate is not None and sell_rate > 0:
            keep = sell_rate * (1 - settings.target_margin_pct / HUNDRED)
            target = dollars(min(expected, keep))
        max_buy = dollars(target * (1 + settings.max_over_target_pct / HUNDRED))
        if sell_rate is not None and sell_rate > 0:
            floor = dollars(sell_rate * (1 - settings.min_margin_pct / HUNDRED))
            max_buy = min(max_buy, floor)
            margin = sell_rate - expected
            margin_pct = pct(margin, sell_rate)

    decision: PriceDecision
    if missing:
        decision, reasons = "review", [missing, *reasons]
    elif sell_rate is None or sell_rate <= 0:
        decision = "review"
        reasons.insert(0, "the tender names no rate")
    elif expected is None or margin_pct is None:
        decision = "review"
        reasons.insert(0, "no market rate and no loads of our own on this lane")
    elif margin_pct >= settings.target_margin_pct:
        decision = "accept"
        at = f"margin {margin_pct}% at the expected carrier cost ${expected:,.0f}"
        reasons.insert(0, f"{at}, target {settings.target_margin_pct}%")
    else:
        lowest = market.low if market is not None else history.low
        low_pct = pct(sell_rate - lowest, sell_rate) if lowest is not None else None
        if lowest is not None and low_pct is not None and low_pct < settings.min_margin_pct:
            decision = "decline"
            even = f"even at the lowest carrier cost ${lowest:,.0f} the margin is {low_pct}%"
            reasons.insert(0, f"{even}, under the minimum {settings.min_margin_pct}%")
        else:
            decision = "review"
            at = f"margin {margin_pct}% at the expected carrier cost ${expected:,.0f}"
            reasons.insert(0, f"{at} is under the target {settings.target_margin_pct}%")
    return PriceRecommendation(
        decision=decision,
        reasons=reasons,
        sell_rate=sell_rate,
        miles=miles,
        market=market,
        history=history,
        expected_cost=expected,
        target_buy=target,
        max_buy=max_buy,
        margin=margin,
        margin_pct=margin_pct,
    )
