import pytest

from dispatch.domain import Direction, InvalidTransitionError, Load, LoadStatus, transition
from dispatch.domain.status import can_transition

S = LoadStatus
BROKERED_HAPPY_PATH = [
    S.PARSED, S.PRICED, S.TENDER_ACCEPTED, S.POSTED, S.OFFERS, S.CARRIER_VETTED, S.BOOKED,
    S.DISPATCHED, S.AT_PICKUP, S.IN_TRANSIT, S.AT_DELIVERY, S.DELIVERED, S.POD_RECEIVED,
    S.INVOICED, S.PAID,
]  # fmt: skip


def _load(direction: Direction = Direction.BROKERED) -> Load:
    return Load(tenant_id="t", direction=direction)


def test_brokered_happy_path() -> None:
    load = _load()
    for status in BROKERED_HAPPY_PATH:
        load = transition(load, status)
    assert load.status is S.PAID


def test_carrier_load_is_booked_straight_from_rate_confirmation() -> None:
    load = transition(_load(Direction.CARRIER), S.PARSED)
    assert transition(load, S.BOOKED).status is S.BOOKED


def test_carrier_load_cannot_take_brokered_steps() -> None:
    load = transition(transition(_load(Direction.CARRIER), S.PARSED), S.PRICED)
    with pytest.raises(InvalidTransitionError):
        transition(load, S.TENDER_ACCEPTED)


def test_cannot_skip_tender_acceptance() -> None:
    load = transition(transition(_load(), S.PARSED), S.PRICED)
    with pytest.raises(InvalidTransitionError):
        transition(load, S.POSTED)


def test_hold_returns_only_to_previous_state() -> None:
    held = transition(transition(_load(), S.PARSED), S.ON_HOLD)
    assert held.hold_from is S.PARSED
    with pytest.raises(InvalidTransitionError):
        transition(held, S.PRICED)
    resumed = transition(held, S.PARSED)
    assert resumed.status is S.PARSED and resumed.hold_from is None


def test_terminal_states_are_final() -> None:
    cancelled = transition(_load(), S.CANCELLED)
    assert not can_transition(Direction.BROKERED, cancelled.status, S.PARSED)
    with pytest.raises(InvalidTransitionError):
        transition(cancelled, S.CANCELLED)


def test_transition_does_not_mutate_input() -> None:
    load = _load()
    transition(load, S.PARSED)
    assert load.status is S.NEW
