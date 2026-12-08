from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from dispatch.domain import (
    Address,
    Direction,
    Facility,
    Load,
    Rates,
    Stop,
    StopType,
    TimeWindow,
)


def _stop(seq: int, kind: StopType, city: str, state: str) -> Stop:
    return Stop(seq=seq, type=kind, facility=Facility(address=Address(city=city, state=state)))


def test_stops_are_sorted_and_lane_uses_first_pickup_last_delivery() -> None:
    load = Load(
        tenant_id="t",
        direction=Direction.BROKERED,
        stops=[
            _stop(3, StopType.DELIVERY, "TAUNTON", "ma"),
            _stop(1, StopType.PICKUP, "baldwinsville", "NY"),
            _stop(2, StopType.DELIVERY, "Albany", "NY"),
        ],
    )
    assert [s.seq for s in load.stops] == [1, 2, 3]
    assert load.lane() == "Baldwinsville, NY → Taunton, MA"


def test_duplicate_stop_sequence_rejected() -> None:
    with pytest.raises(ValidationError):
        Load(
            tenant_id="t",
            direction=Direction.BROKERED,
            stops=[_stop(1, StopType.PICKUP, "A", "NY"), _stop(1, StopType.DELIVERY, "B", "MA")],
        )


def test_naive_datetimes_rejected() -> None:
    with pytest.raises(ValidationError):
        TimeWindow(start=datetime(2025, 3, 31, 7, 0))


def test_window_end_before_start_rejected() -> None:
    start = datetime(2025, 3, 31, 7, 0, tzinfo=UTC)
    with pytest.raises(ValidationError):
        TimeWindow(start=start, end=start.replace(hour=6))


def test_margin() -> None:
    assert Rates(buy_rate=Decimal("732"), sell_rate=Decimal("1000")).margin == Decimal("268")
    assert Rates(sell_rate=Decimal("1000")).margin is None
