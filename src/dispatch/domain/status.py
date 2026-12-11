"""Load status state machine.

Both directions share the same tail (dispatch → tracking → POD → billing).
Brokered loads go through tender / posting / vetting; carrier-side loads go
through negotiation with a broker, or straight to BOOKED when a broker's rate
confirmation arrives.

CANCELLED and ON_HOLD are reachable from any non-terminal state; ON_HOLD returns
only to the state it was entered from (stored on the load as `hold_from`).
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dispatch.domain.models import Direction, Load


class LoadStatus(StrEnum):
    NEW = "new"
    PARSED = "parsed"
    PRICED = "priced"
    TENDER_ACCEPTED = "tender_accepted"
    TENDER_DECLINED = "tender_declined"
    POSTED = "posted"
    OFFERS = "offers"
    CARRIER_VETTED = "carrier_vetted"
    NEGOTIATING = "negotiating"
    BOOKED = "booked"
    DISPATCHED = "dispatched"
    AT_PICKUP = "at_pickup"
    IN_TRANSIT = "in_transit"
    AT_DELIVERY = "at_delivery"
    DELIVERED = "delivered"
    POD_RECEIVED = "pod_received"
    INVOICED = "invoiced"
    PAID = "paid"
    CANCELLED = "cancelled"
    ON_HOLD = "on_hold"


S = LoadStatus

TERMINAL: frozenset[LoadStatus] = frozenset({S.PAID, S.CANCELLED, S.TENDER_DECLINED})
# a carrier has the load: what we pay is agreed
BOOKED_OR_LATER: frozenset[LoadStatus] = frozenset(
    {S.BOOKED, S.DISPATCHED, S.AT_PICKUP, S.IN_TRANSIT, S.AT_DELIVERY, S.DELIVERED,
     S.POD_RECEIVED, S.INVOICED, S.PAID}
)  # fmt: skip

# posted, and maybe carriers' offers on it already: posting more keeps the status
ON_THE_BOARDS: frozenset[LoadStatus] = frozenset({S.POSTED, S.OFFERS})

_TAIL: dict[LoadStatus, set[LoadStatus]] = {
    S.BOOKED: {S.DISPATCHED},
    # Tracking providers do not always report every intermediate milestone.
    S.DISPATCHED: {S.AT_PICKUP, S.IN_TRANSIT},
    S.AT_PICKUP: {S.IN_TRANSIT},
    S.IN_TRANSIT: {S.AT_DELIVERY, S.DELIVERED},
    S.AT_DELIVERY: {S.DELIVERED},
    S.DELIVERED: {S.POD_RECEIVED},
    S.POD_RECEIVED: {S.INVOICED},
    S.INVOICED: {S.PAID},
}

_BROKERED: dict[LoadStatus, set[LoadStatus]] = {
    S.NEW: {S.PARSED},
    S.PARSED: {S.PRICED},
    S.PRICED: {S.TENDER_ACCEPTED, S.TENDER_DECLINED},
    S.TENDER_ACCEPTED: {S.POSTED},
    S.POSTED: {S.OFFERS},
    S.OFFERS: {S.CARRIER_VETTED},
    # A carrier can fall through after vetting: back to collecting offers or repost.
    S.CARRIER_VETTED: {S.BOOKED, S.OFFERS, S.POSTED},
    **_TAIL,
}

_CARRIER: dict[LoadStatus, set[LoadStatus]] = {
    S.NEW: {S.PARSED},
    # A broker's rate confirmation means the load is already booked.
    S.PARSED: {S.PRICED, S.BOOKED},
    S.PRICED: {S.NEGOTIATING},
    S.NEGOTIATING: {S.BOOKED, S.PRICED},
    **_TAIL,
}


class InvalidTransitionError(ValueError):
    def __init__(self, direction: str, current: LoadStatus, target: LoadStatus) -> None:
        super().__init__(f"{direction} load cannot move from {current} to {target}")
        self.current = current
        self.target = target


def _graph(direction: Direction) -> dict[LoadStatus, set[LoadStatus]]:
    from dispatch.domain.models import Direction

    return _BROKERED if direction is Direction.BROKERED else _CARRIER


def can_transition(
    direction: Direction,
    current: LoadStatus,
    target: LoadStatus,
    *,
    hold_from: LoadStatus | None = None,
) -> bool:
    if current in TERMINAL:
        return False
    if target is S.CANCELLED:
        return True
    if current is S.ON_HOLD:
        return target is hold_from
    if target is S.ON_HOLD:
        return True
    return target in _graph(direction).get(current, set())


def transition(load: Load, target: LoadStatus) -> Load:
    """Return a copy of `load` moved to `target`, or raise InvalidTransitionError."""
    if not can_transition(load.direction, load.status, target, hold_from=load.hold_from):
        raise InvalidTransitionError(load.direction.value, load.status, target)
    hold_from = load.status if target is S.ON_HOLD else None
    return load.model_copy(update={"status": target, "hold_from": hold_from})
