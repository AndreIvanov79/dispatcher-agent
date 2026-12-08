"""Compact, JSON-serializable views of domain objects for tool results."""

from __future__ import annotations

import json
from typing import Any

from dispatch.domain import Load, Stop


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
        "low_confidence_fields": load.low_confidence_fields,
    }
