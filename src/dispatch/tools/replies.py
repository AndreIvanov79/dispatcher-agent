"""What the shipper is told. The tools send it; approval cards show it first, word
for word, so the person approving sees exactly what will go out."""

from __future__ import annotations

from dispatch.domain import Load


def accept_text(load: Load, note: str | None = None) -> str:
    text = f"We accept load tender {load.refs.shipment_id or load.id} ({load.lane()})."
    return f"{text} {note}" if note else text


def decline_text(load: Load, reason: str) -> str:
    return f"We decline load tender {load.refs.shipment_id or load.id}: {reason}"
