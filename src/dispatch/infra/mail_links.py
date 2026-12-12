"""Mail we sent about loads: an answer to it (In-Reply-To, References) belongs to that
load. `SystemDB` keeps the links; memory here for tests and offline runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class MailLink:
    load_id: str
    purpose: str  # counter_offer:<offer id> | rate_confirmation:<offer id>

    @property
    def kind(self) -> str:
        return self.purpose.partition(":")[0]

    @property
    def offer_id(self) -> str | None:
        return self.purpose.partition(":")[2] or None


class MailLinks(Protocol):
    def link_mail(self, tenant_id: str, message_id: str, load_id: str, purpose: str) -> None:
        """Remember that our mail with this Message-ID was about this load."""
        ...

    def link_of(self, tenant_id: str, message_ids: list[str]) -> MailLink | None:
        """What an answer belongs to: the latest of its thread's Message-IDs we sent."""
        ...


@dataclass
class MemoryMailLinks:
    links: dict[tuple[str, str], MailLink] = field(default_factory=dict)

    def link_mail(self, tenant_id: str, message_id: str, load_id: str, purpose: str) -> None:
        self.links.setdefault((tenant_id, message_id), MailLink(load_id, purpose))

    def link_of(self, tenant_id: str, message_ids: list[str]) -> MailLink | None:
        found = (self.links.get((tenant_id, m)) for m in reversed(message_ids))
        return next((link for link in found if link), None)
