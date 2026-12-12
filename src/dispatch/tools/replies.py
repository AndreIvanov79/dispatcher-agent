"""What the shipper is told. The tools send it; approval cards show it first, word
for word, so the person approving sees exactly what will go out."""

from __future__ import annotations

from decimal import Decimal

from dispatch.domain import BookedCarrier, Load, Offer


def accept_text(load: Load, note: str | None = None) -> str:
    text = f"We accept load tender {load.refs.shipment_id or load.id} ({load.lane()})."
    return f"{text} {note}" if note else text


def decline_text(load: Load, reason: str) -> str:
    return f"We decline load tender {load.refs.shipment_id or load.id}: {reason}"


# --- carriers ---------------------------------------------------------------------------


def _pickup(load: Load) -> str:
    origin = load.origin
    if origin is None or origin.appointment is None:
        return ""
    return f", pickup {origin.appointment.start:%a %m/%d %H:%M}"


def counter_subject(load: Load) -> str:
    return f"Load {load.refs.shipment_id or load.id} ({load.lane()}): our counter-offer"


def counter_text(load: Load, offer: Offer, amount: Decimal, note: str | None = None) -> str:
    """The carrier gets this, word for word (the approval card shows it first)."""
    name = load.refs.shipment_id or load.id
    lines = [
        f"Thank you for your offer of ${offer.amount:,.2f} on load {name} "
        f"({load.lane()}{_pickup(load)}), {offer.carrier()}.",
        f"We can do ${amount:,.2f} all in.{' ' + note if note else ''}",
        "Reply to this email to confirm and we will send the rate confirmation.",
    ]
    return "\n\n".join(lines)


def rate_con_subject(load: Load) -> str:
    return f"Rate confirmation - load {load.refs.shipment_id or load.id} ({load.lane()})"


def rate_con_text(load: Load, carrier: BookedCarrier) -> str:
    name = load.refs.shipment_id or load.id
    return "\n\n".join(
        [
            f"Load {name} ({load.lane()}{_pickup(load)}) is booked with {carrier.label()} "
            f"for ${carrier.rate:,.2f} all in.",
            "The rate confirmation is attached. Please sign it and send it back as a reply "
            "to this email before the truck is dispatched.",
        ]
    )
