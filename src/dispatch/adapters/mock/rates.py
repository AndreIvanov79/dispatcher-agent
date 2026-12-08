from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.adapters.mock.mileage import mock_miles
from dispatch.domain import EquipmentType
from dispatch.ports.base import Capability, Port
from dispatch.ports.rates import Lane, MarketRate
from dispatch.registry import register

RATE_PER_MILE = {
    EquipmentType.VAN: Decimal("2.40"),
    EquipmentType.REEFER: Decimal("2.85"),
    EquipmentType.FLATBED: Decimal("2.75"),
}


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("1"), rounding=ROUND_HALF_UP)


@register(Port.RATES, "mock")
class MockRates(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.MARKET_RATE})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def get_market_rate(self, lane: Lane) -> MarketRate:
        self._record("get_market_rate", lane=lane.model_dump(mode="json"))
        miles = mock_miles(lane.origin, lane.destination)
        rpm = RATE_PER_MILE.get(lane.equipment, Decimal("2.50"))
        avg = rpm * miles
        return MarketRate(
            provider=self.provider,
            lane=lane,
            rate_per_mile=rpm,
            total_low=_money(avg * Decimal("0.90")),
            total_avg=_money(avg),
            total_high=_money(avg * Decimal("1.12")),
            miles=miles,
            sample_size=42,
        )
