"""A load's postings on the load boards after the first post: a new rate, and taking
them down once the load no longer needs carriers (booked, cancelled, or the pickup
date passed).

Both act on every live posting of the load and keep going when one board fails: what
did happen is saved on the load, what did not is reported. Taking a posting down twice
is harmless (a board that no longer has it counts as done), so a retry is safe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from dispatch.domain import Load, LoadPosting, LoadStatus
from dispatch.domain.status import BOOKED_OR_LATER
from dispatch.ports.base import Capability, ConflictError, NotFoundError, Port, PortError
from dispatch.registry import Providers

log = logging.getLogger(__name__)

Key = tuple[str, str]  # (board, posting id)
EndStatus = Literal["removed", "expired"]


def live(load: Load) -> list[LoadPosting]:
    return [p for p in load.postings if p.status == "active"]


def board_name(board: Any) -> str:
    """The name a board's postings carry (`LoadPosting.board`)."""
    return str(getattr(board, "board_name", board.provider))


def board_for(providers: Providers, posting: LoadPosting) -> Any | None:
    return next((b for b in providers.all(Port.LOADBOARD) if board_name(b) == posting.board), None)


@dataclass
class Outcome:
    load: Load  # as saved
    changed: list[LoadPosting] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # "board: what went wrong"


async def change_rate(providers: Providers, load: Load, rate: Decimal) -> Outcome:
    """Offer `rate` on every live posting of the load."""
    changed: dict[Key, LoadPosting] = {}
    problems: list[str] = []
    for posting in live(load):
        board = board_for(providers, posting)
        if board is None or Capability.UPDATE_POSTING not in board.capabilities:
            problems.append(f"{posting.board}: its postings cannot be changed here")
            continue
        try:
            await board.update_posting(posting.posting_id, rate)
        except NotFoundError:  # gone on the board (expired there): say so on the load
            changed[_key(posting)] = posting.model_copy(update={"status": "expired"})
            problems.append(f"{posting.board}: posting {posting.posting_id} is no longer live")
            continue
        except PortError as exc:
            problems.append(f"{posting.board}: {exc}")
            continue
        changed[_key(posting)] = posting.model_copy(update={"rate": rate})
    saved = await save(providers, load.id, changed)
    return Outcome(saved, [p for p in changed.values() if p.status == "active"], problems)


async def take_down(providers: Providers, load: Load, *, status: EndStatus = "removed") -> Outcome:
    """Remove every live posting of the load from its board."""
    changed: dict[Key, LoadPosting] = {}
    problems: list[str] = []
    for posting in live(load):
        board = board_for(providers, posting)
        if board is None or Capability.REMOVE_POSTING not in board.capabilities:
            problems.append(f"{posting.board}: postings cannot be removed here")
            continue
        try:
            await board.remove_posting(posting.posting_id)
        except NotFoundError:
            pass  # the board no longer has it: that is what we wanted
        except PortError as exc:
            problems.append(f"{posting.board}: {exc}")
            continue
        changed[_key(posting)] = posting.model_copy(update={"status": status})
    saved = await save(providers, load.id, changed)
    return Outcome(saved, list(changed.values()), problems)


async def save(providers: Providers, load_id: str, changed: dict[Key, LoadPosting]) -> Load:
    """Put the changed postings on the load. A concurrent change of the load (a version
    conflict) must not lose what the boards already did: re-read and apply again."""
    for _ in range(5):
        current = await providers.storage.get(load_id)
        if not changed:
            return current
        postings = [changed.get(_key(p), p) for p in current.postings]
        try:
            return await providers.storage.upsert(
                current.model_copy(update={"postings": postings}),
                expected_version=current.version,
            )
        except ConflictError:
            continue
    raise ConflictError(f"load {load_id} kept changing; posting changes {changed} were not saved")


def _key(posting: LoadPosting) -> Key:
    return (posting.board, posting.posting_id)


def pickup_date_passed(load: Load, now: datetime) -> bool:
    """The day of the pickup is over where the pickup is."""
    origin = load.origin
    if origin is None or origin.appointment is None:
        return False
    start = origin.appointment.start
    return now.astimezone(start.tzinfo).date() > start.date()


def why_take_down(load: Load, now: datetime) -> tuple[str, EndStatus] | None:
    """Why the load's live postings should come down now, if they should."""
    if not live(load):
        return None
    if load.status in BOOKED_OR_LATER:
        return "the load is booked", "removed"
    if load.status is LoadStatus.CANCELLED:
        return "the load was cancelled", "removed"
    if pickup_date_passed(load, now):
        origin = load.origin
        assert origin is not None and origin.appointment is not None
        return f"its pickup date {origin.appointment.start:%m/%d} has passed", "expired"
    return None
