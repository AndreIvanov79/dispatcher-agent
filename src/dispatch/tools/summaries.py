"""Compact, JSON-serializable views of domain objects for tool results."""

from __future__ import annotations

import json
from typing import Any

from dispatch.domain import Load, Offer, PriceRecommendation, Stop
from dispatch.negotiation import countered, next_step


def to_json(data: Any) -> str:
    return json.dumps(data, default=str, ensure_ascii=False)


def _stop(stop: Stop) -> dict[str, Any]:
    appt = stop.appointment
    return {
        "seq": stop.seq,
        "type": stop.type.value,
        "facility": stop.facility.name,
        "address": stop.facility.address.model_dump(exclude_none=True),
        "appointment_start": appt.start.isoformat() if appt else None,
        "appointment_end": appt.end.isoformat() if appt and appt.end else None,
    }


def load_summary(load: Load) -> dict[str, Any]:
    return {
        "load_id": load.id,
        "direction": load.direction.value,
        "status": load.status.value,
        "customer": load.customer_name,
        "lane": load.lane(),
        "shipment_id": load.refs.shipment_id,
        "equipment": load.equipment.value if load.equipment else None,
        "commodity": load.commodity,
        "weight_lbs": load.weight_lbs,
        "stops": [_stop(s) for s in load.stops],
        "rates": {
            "currency": load.rates.currency,
            "linehaul": load.rates.linehaul,
            "sell_rate": load.rates.sell_rate,
            "target_buy_rate": load.rates.buy_rate,
            "margin": load.rates.margin,
        },
        "response_required_by": (
            load.response_required_by.isoformat() if load.response_required_by else None
        ),
        "postings": [p.model_dump(mode="json") for p in load.postings],
        "offers": len(load.offers),
        "booked_carrier": load.carrier.label() if load.carrier else None,
        "low_confidence_fields": load.low_confidence_fields,
    }


def price_summary(load: Load, price: PriceRecommendation) -> dict[str, Any]:
    """The recommendation as the agents read it, with rates per mile."""
    market = price.market
    miles = price.miles
    return {
        "load_id": load.id,
        "decision": price.decision,
        "reasons": price.reasons,
        "sell_rate": price.sell_rate,
        "sell_per_mile": price.per_mile(price.sell_rate),
        "miles": miles.miles if miles else None,
        "miles_source": miles.source if miles else None,
        "miles_estimated": miles.estimated if miles else None,
        "market": (
            {
                "provider": market.provider,
                "low": market.low,
                "avg": market.avg,
                "high": market.high,
            }
            if market
            else None
        ),
        "own_history": price.history.model_dump(mode="json"),
        "expected_carrier_cost": price.expected_cost,
        "target_buy": price.target_buy,
        "target_buy_per_mile": price.per_mile(price.target_buy),
        "max_buy": price.max_buy,
        "expected_margin": price.margin,
        "expected_margin_pct": price.margin_pct,
        "priced_at": price.priced_at.isoformat(),
    }


def offer_summary(load: Load, offer: Offer) -> dict[str, Any]:
    """An offer as the negotiation agent reads it. `we_countered`: our latest counter
    to this carrier on this load, on any of its offers (a carrier is countered once)."""
    vetting = offer.vetting
    return {
        "offer_id": offer.id,
        "carrier": offer.carrier(),
        "mc_number": offer.mc_number,
        "dot_number": offer.dot_number,
        "amount": offer.amount,
        "channel": offer.channel,
        "can_email": offer.contact_email is not None,
        "received_at": offer.received_at.isoformat(),
        "notes": offer.notes,
        "vetting": (
            {
                "verdict": vetting.verdict.value,
                "reasons": vetting.reasons,
                "legal_name": vetting.legal_name,
            }
            if vetting
            else None
        ),
        "we_countered": countered(load, offer),
    }


def offers_summary(load: Load) -> dict[str, Any]:
    """The offers, cheapest first, and `next_step`: what the rules say to do now."""
    offers = sorted(load.offers, key=lambda o: (o.amount, o.received_at))
    price = load.pricing
    return {
        "load_id": load.id,
        "status": load.status.value,
        "booked": load.carrier.model_dump(mode="json") if load.carrier else None,
        "target_buy": price.target_buy if price else None,
        "max_buy": price.max_buy if price else None,
        "next_step": next_step(load).as_dict(load.id),
        "offers": [offer_summary(load, o) for o in offers],
    }
