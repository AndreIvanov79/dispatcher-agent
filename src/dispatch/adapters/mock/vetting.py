from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import VettingReport, VettingVerdict
from dispatch.ports.base import Capability, Port
from dispatch.ports.vetting import CarrierProfile
from dispatch.registry import register


@register(Port.VETTING, "mock")
class MockVetting(CallRecorder):
    """Deterministic verdicts by the last digit of the MC/DOT number:
    0 → fail (authority inactive), 1 → warn (authority younger than 90 days), else pass."""

    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CARRIER_LOOKUP, Capability.CARRIER_VET}
    )

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    async def lookup(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> CarrierProfile:
        self._record("lookup", mc_number=mc_number, dot_number=dot_number)
        number = (mc_number or dot_number or "").strip()
        return CarrierProfile(
            provider=self.provider,
            mc_number=mc_number,
            dot_number=dot_number,
            legal_name=f"Mock Carrier {number[-4:] or 'X'} LLC",
            authority_active=not number.endswith("0"),
            insurance_on_file=True,
            safety_rating="satisfactory",
        )

    async def vet(
        self, *, mc_number: str | None = None, dot_number: str | None = None
    ) -> VettingReport:
        self._record("vet", mc_number=mc_number, dot_number=dot_number)
        profile = await self.lookup(mc_number=mc_number, dot_number=dot_number)
        number = (mc_number or dot_number or "").strip()
        if number.endswith("0"):
            verdict, reasons = VettingVerdict.FAIL, ["operating authority is not active"]
        elif number.endswith("1"):
            verdict, reasons = VettingVerdict.WARN, ["authority granted less than 90 days ago"]
        else:
            verdict, reasons = VettingVerdict.PASS, []
        return VettingReport(
            mc_number=mc_number,
            dot_number=dot_number,
            legal_name=profile.legal_name,
            verdict=verdict,
            reasons=reasons,
            provider=self.provider,
        )
