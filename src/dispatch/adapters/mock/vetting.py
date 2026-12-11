from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import Address, VettingReport, VettingVerdict
from dispatch.ports.base import Capability, Port
from dispatch.ports.vetting import CarrierProfile
from dispatch.registry import register


@register(Port.VETTING, "mock")
class MockVetting(CallRecorder):
    """Deterministic verdicts by the last digit of the MC/DOT number:
    0 → fail (authority inactive), 1 → warn (authority younger than 90 days), else pass.
    `contact_email` is recorded but does not change the verdict."""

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
        tag = number[-4:] or "X"
        active = not number.endswith("0")
        if number.endswith("1"):
            granted = datetime.now(UTC).date() - timedelta(days=30)
        else:
            granted = date(2018, 3, 1)
        return CarrierProfile(
            provider=self.provider,
            mc_number=mc_number,
            dot_number=dot_number,
            legal_name=f"Mock Carrier {tag} LLC",
            allowed_to_operate=active,
            authority_active=active,
            authority_status="active" if active else "inactive",
            authority_granted_on=granted,
            out_of_service=False,
            safety_rating="satisfactory",
            insurance_on_file=True,
            bipd_on_file_usd=750_000,
            bipd_required_usd=750_000,
            physical_address=Address(
                line1="100 Mock Way", city="Springfield", state="IL", postal_code="62701"
            ),
            phone="(555) 010-0199",
            email=f"dispatch@mock-carrier-{tag.lower()}.example",
        )

    async def vet(
        self,
        *,
        mc_number: str | None = None,
        dot_number: str | None = None,
        contact_email: str | None = None,
    ) -> VettingReport:
        self._record("vet", mc_number=mc_number, dot_number=dot_number, contact_email=contact_email)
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
