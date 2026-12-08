"""In-memory mock adapters for every port.

They follow the port contracts and record every call in `self.calls`, so tests
can assert on side effects (for example, that a load was posted exactly once).
Real providers replace them in the tenant config without touching agents.
"""

from dispatch.adapters.mock import (  # noqa: F401  (import registers the adapters)
    accounting,
    documents,
    edi,
    eld,
    factoring,
    loadboard,
    mail,
    messaging,
    mileage,
    rates,
    storage,
    tracking,
    vetting,
)
