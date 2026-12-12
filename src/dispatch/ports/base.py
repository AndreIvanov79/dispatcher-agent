"""Shared building blocks for ports.

A *port* is a `Protocol` describing what the application needs from the outside
world (storage, a load board, a vetting service...). An *adapter* implements a
port for one provider. Each adapter declares the capabilities it supports, so
tools can be offered to agents only when a configured provider can serve them.
"""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Protocol, runtime_checkable


class Port(StrEnum):
    STORAGE = "storage"
    MAIL = "mail"
    LOADBOARD = "loadboard"
    RATES = "rates"
    MILEAGE = "mileage"
    VETTING = "vetting"
    TRACKING = "tracking"
    ELD = "eld"
    ACCOUNTING = "accounting"
    FACTORING = "factoring"
    EDI = "edi"
    MESSAGING = "messaging"
    DOCUMENTS = "documents"


class Capability(StrEnum):
    # storage
    LOADS_READ = "loads.read"
    LOADS_WRITE = "loads.write"
    CARRIERS = "storage.carriers"  # carriers we dealt with and how they were vetted
    # mail
    MAIL_READ = "mail.read"
    MAIL_SEND = "mail.send"
    # load boards
    POST_LOAD = "loadboard.post_load"
    UPDATE_POSTING = "loadboard.update_posting"
    REMOVE_POSTING = "loadboard.remove_posting"
    SEARCH_LOADS = "loadboard.search_loads"
    SEARCH_TRUCKS = "loadboard.search_trucks"
    # pricing
    MARKET_RATE = "rates.market_rate"
    MILEAGE = "mileage.miles"
    # carriers
    CARRIER_LOOKUP = "vetting.lookup"
    CARRIER_VET = "vetting.vet"
    # in transit
    TRACK_LOAD = "tracking.track"
    ELD_LOCATION = "eld.location"
    ELD_HOS = "eld.hos"
    # money
    INVOICE = "accounting.invoice"
    FACTOR = "factoring.submit"
    # EDI
    EDI_990 = "edi.990"
    EDI_214 = "edi.214"
    EDI_210 = "edi.210"
    # comms and docs
    SEND_MESSAGE = "messaging.send"
    RENDER_DOCUMENT = "documents.render"


@runtime_checkable
class Provider(Protocol):
    """Every adapter exposes its provider id and capabilities."""

    provider: ClassVar[str]
    capabilities: ClassVar[frozenset[Capability]]


class PortError(Exception):
    """Base class for adapter failures, normalized across providers."""


class NotFoundError(PortError):
    pass


class ConflictError(PortError):
    """Optimistic-locking conflict: the record changed since it was read."""


class CapabilityNotSupportedError(PortError):
    pass


class ProviderUnavailableError(PortError):
    """Transient failure (timeout, rate limit, 5xx); safe to retry."""


class AuthenticationError(PortError):
    """Credentials are missing, revoked or lack a permission; a person must fix them."""
