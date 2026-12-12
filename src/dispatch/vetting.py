"""Vetting the carriers behind a load's offers, before anyone negotiates with them.

    each new offer → its carrier, by MC (else DOT), on every vetting provider
        → the worst verdict wins, reasons from each provider
        → kept on the offer and, where the storage keeps carriers, on the carrier
          (reused for a day while the carrier writes from the same address)
    → a load with a passed carrier is CARRIER_VETTED

Deterministic: no model. A provider that cannot answer makes the verdict a warning;
a carrier a provider does not know fails.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from dispatch.domain import (
    Carrier,
    Load,
    LoadStatus,
    Offer,
    VettingReport,
    VettingVerdict,
    transition,
)
from dispatch.ports.base import Capability, ConflictError, NotFoundError, Port, PortError
from dispatch.ports.storage import CarrierRepository
from dispatch.registry import Providers

log = logging.getLogger(__name__)

FRESH = timedelta(hours=24)
_SEVERITY = {VettingVerdict.PASS: 0, VettingVerdict.WARN: 1, VettingVerdict.FAIL: 2}


def worst(reports: list[VettingReport]) -> VettingReport:
    """One report from several providers: the worst verdict, every reason."""
    if len(reports) == 1:
        return reports[0]
    verdict = max((r.verdict for r in reports), key=_SEVERITY.__getitem__)
    reasons = [f"{r.provider}: {reason}" for r in reports for reason in r.reasons]
    first = reports[0]
    return VettingReport(
        mc_number=first.mc_number,
        dot_number=first.dot_number,
        legal_name=next((r.legal_name for r in reports if r.legal_name), None),
        verdict=verdict,
        reasons=reasons,
        provider="+".join(r.provider for r in reports),
    )


def _carriers(providers: Providers) -> CarrierRepository | None:
    storage = providers.storage
    if Capability.CARRIERS in storage.capabilities and isinstance(storage, CarrierRepository):
        return storage
    return None


async def vet(providers: Providers, offer: Offer, now: datetime | None = None) -> VettingReport:
    """The carrier behind one offer."""
    now = now or datetime.now(UTC)
    mc, dot = offer.mc_number, offer.dot_number
    if not (mc or dot):
        return VettingReport(verdict=VettingVerdict.WARN, provider="-",
                             reasons=["no MC or DOT number: not vetted"])  # fmt: skip
    carriers = _carriers(providers)
    known = await carriers.find_carrier(mc_number=mc, dot_number=dot) if carriers else None
    last = known.last_vetting if known else None
    same_address = known is not None and offer.contact_email in (None, known.email)
    if last is not None and same_address and now - last.checked_at < FRESH:
        return last
    vetters = providers.with_capability(Port.VETTING, Capability.CARRIER_VET)
    if not vetters:
        missing = ["no vetting provider is configured"]
        return VettingReport(mc_number=mc, dot_number=dot, verdict=VettingVerdict.WARN,
                             provider="-", reasons=missing)  # fmt: skip
    reports = [await _ask(v, offer) for v in vetters]
    report = worst(reports)
    if carriers is not None:
        carrier = known or Carrier(tenant_id=providers.tenant_id, name=offer.party_name)
        update = {"mc_number": mc or carrier.mc_number, "dot_number": dot or carrier.dot_number,
                  "name": report.legal_name or carrier.name, "last_vetting": report,
                  "email": offer.contact_email or carrier.email,
                  "phone": offer.contact_phone or carrier.phone}  # fmt: skip
        await carriers.upsert_carrier(carrier.model_copy(update=update))
    return report


async def _ask(vetter: object, offer: Offer) -> VettingReport:
    provider = str(getattr(vetter, "provider", type(vetter).__name__))
    number = f"MC {offer.mc_number}" if offer.mc_number else f"DOT {offer.dot_number}"
    try:
        report: VettingReport = await vetter.vet(  # type: ignore[attr-defined]
            mc_number=offer.mc_number,
            dot_number=offer.dot_number,
            contact_email=offer.contact_email,
        )
        return report
    except NotFoundError:
        return VettingReport(mc_number=offer.mc_number, dot_number=offer.dot_number,
                             verdict=VettingVerdict.FAIL, provider=provider,
                             reasons=[f"{provider} does not know {number}"])  # fmt: skip
    except PortError as exc:
        log.warning("vetting %s on %s failed: %s", number, provider, exc)
        return VettingReport(mc_number=offer.mc_number, dot_number=offer.dot_number,
                             verdict=VettingVerdict.WARN, provider=provider,
                             reasons=[f"{provider} could not check it: {exc}"])  # fmt: skip


async def vet_offers(providers: Providers, load_id: str, now: datetime | None = None) -> Load:
    """Vet every offer on the load not vetted yet; a load with a passed carrier moves
    to CARRIER_VETTED. Returns the stored load."""
    storage = providers.storage
    load = await storage.get(load_id)
    reports = {o.id: await vet(providers, o, now) for o in load.offers if o.vetting is None}
    for _ in range(5):
        offers = [o.model_copy(update={"vetting": reports[o.id]}) if o.id in reports else o
                  for o in load.offers]  # fmt: skip
        updated = load.model_copy(update={"offers": offers})
        passed = any(o.vetting and o.vetting.verdict is VettingVerdict.PASS for o in offers)
        if passed and updated.status is LoadStatus.OFFERS:
            updated = transition(updated, LoadStatus.CARRIER_VETTED)
        if updated == load:
            return load
        try:
            return await storage.upsert(updated, expected_version=load.version)
        except ConflictError:  # an offer came in meanwhile: apply to the new version
            load = await storage.get(load_id)
    raise ConflictError(f"load {load_id} kept changing; its offers' vetting was not kept")
