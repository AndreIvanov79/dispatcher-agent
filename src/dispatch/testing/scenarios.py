"""Scripted agent behaviour shared by both agent runtimes' offline modes and tests.

A scenario looks at the conversation so far (in a neutral form) and returns the
next action. It never counts calls, so it behaves the same after a restart and a
resume. Each runtime adapts it: the langchain runtime through a fake chat model,
the anthropic runtime through a fake Messages API.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from dispatch.extraction import run_template_parsers
from dispatch.intake import triage_by_rules
from dispatch.offers import read_by_template

_LOAD_ID = re.compile(r"\bld_[0-9a-f]+\b")


@dataclass(frozen=True)
class Turn:
    kind: Literal["user", "text", "tool_call", "tool_result"]
    text: str = ""
    name: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False


@dataclass(frozen=True)
class CallTool:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    text: str


Action = CallTool | Reply
Scenario = Callable[[list[Turn]], Action]
Extractor = Callable[[str], dict[str, Any]]


def _load_id(turns: list[Turn]) -> str:
    for turn in turns:
        if turn.kind == "user" and (found := _LOAD_ID.search(turn.text)):
            return found.group(0)
    raise ValueError("no load id in the conversation")


def _finish(last: Turn, ok: str, failed: str) -> Reply:
    if last.is_error:
        return Reply(f"{failed}: {last.text}")
    return Reply(ok.format(name=last.name, content=last.text))


def _takes(price: dict[str, Any]) -> bool:
    """The shipper desk prompt's rule: accept, or review with a positive margin."""
    if price["decision"] == "accept":
        return True
    margin = price.get("expected_margin")
    return price["decision"] == "review" and margin is not None and Decimal(str(margin)) > 0


def shipper_desk(turns: list[Turn]) -> Action:
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("get_load", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_load" and not last.is_error:
        return CallTool("get_price", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_price" and not last.is_error:
        price = json.loads(last.text)
        if _takes(price):
            return CallTool("accept_tender", {"load_id": load_id})
        reason = (price["reasons"] or ["rate below market"])[0]
        return CallTool("decline_tender", {"load_id": load_id, "reason": reason})
    if last.kind == "tool_result":
        return _finish(last, "Done: {name}.", "Not done")
    raise ValueError(f"unexpected turn {last.kind}")


def loadboard(turns: list[Turn]) -> Action:
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("get_load", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_load" and not last.is_error:
        return CallTool("get_price", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_price" and not last.is_error:
        target = json.loads(last.text)["target_buy"]
        if target is None:
            return Reply("Not posted: the load needs a rate from a dispatcher.")
        rate = Decimal(str(target)).quantize(Decimal("1"), ROUND_HALF_UP)
        load = next(t for t in turns if t.kind == "tool_result" and t.name == "get_load")
        live = [p for p in json.loads(load.text)["postings"] if p["status"] == "active"]
        if not live:
            return CallTool("post_load", {"load_id": load_id, "rate": float(rate)})
        if all(p["rate"] is not None and Decimal(str(p["rate"])) == rate for p in live):
            return Reply(f"Already posted at {rate}.")
        return CallTool("update_posting", {"load_id": load_id, "rate": float(rate)})
    if last.kind == "tool_result":
        return _finish(last, "Posted: {content}", "Not posted")
    raise ValueError(f"unexpected turn {last.kind}")


def _whole(value: Any) -> float:
    return float(Decimal(str(value)).quantize(Decimal("1"), ROUND_HALF_UP))


def negotiation(turns: list[Turn]) -> Action:
    """The negotiation prompt's rules, deterministically."""
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("list_offers", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "list_offers" and not last.is_error:
        if (listed := json.loads(last.text))["booked"]:
            return Reply(f"Already booked with {listed['booked']['name']}.")
        return CallTool("get_price", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_price" and not last.is_error:
        price = json.loads(last.text)
        listed = next(t for t in turns if t.kind == "tool_result" and t.name == "list_offers")
        passed = [o for o in json.loads(listed.text)["offers"]
                  if o["vetting"] and o["vetting"]["verdict"] == "pass"]  # fmt: skip
        if not passed or price["target_buy"] is None or price["max_buy"] is None:
            return Reply("Waiting: no offer from a carrier that passed vetting.")
        best = passed[0]  # cheapest first
        amount = Decimal(str(best["amount"]))
        target, ceiling = Decimal(str(price["target_buy"])), Decimal(str(price["max_buy"]))
        may_counter = best["we_countered"] is None and best["can_email"]
        book = CallTool("book_carrier", {"load_id": load_id, "offer_id": best["offer_id"]})
        if amount <= target:
            return book
        if may_counter:
            counter = _whole(target if amount <= ceiling else ceiling)
            return CallTool("counter_offer", {"load_id": load_id, "offer_id": best["offer_id"],
                                              "amount": counter})  # fmt: skip
        if amount <= ceiling:
            return book
        return Reply(f"Waiting: {best['carrier']} asks {amount}, above the max buy.")
    if last.kind == "tool_result":
        return _finish(last, "Done: {name}.", "Not done")
    raise ValueError(f"unexpected turn {last.kind}")


def template_extraction(text: str) -> dict[str, Any]:
    """Answers like the extraction agent, using the template parsers (offline demo)."""
    parsed = run_template_parsers(text)
    if parsed is None:
        raise ValueError("offline mode only understands emails a template parser recognizes")
    data: dict[str, Any] = parsed[1].model_dump(mode="json")
    return data


TRIAGE_KEYWORDS = (
    ("rate_confirmation", ("rate confirmation", "rate con ", "load confirmation")),
    ("load_update", ("cancel", "reschedul", "updated appointment", "new appointment")),
    ("load_offer", ("load available", "can you cover", "need a truck", "if you have a truck")),
    (
        "carrier_message",
        (
            "truck available",
            "trucks available",
            "my driver",
            "our driver",
            "can do it for",
            "we can cover",
            "can haul it",
        ),
    ),
)


def template_triage(text: str) -> dict[str, Any]:
    """Answers like the intake agent: template parsers, then keywords (offline demo)."""
    found = triage_by_rules(text)
    if found is not None:
        return found[0].model_dump(mode="json")
    low = text.lower()
    for category, words in TRIAGE_KEYWORDS:
        if any(w in low for w in words):
            reason = f"offline: mentions {next(w for w in words if w in low).strip()!r}"
            return {"category": category, "confidence": "medium", "reason": reason,
                    "shipment_ids": []}  # fmt: skip
    return {"category": "other", "confidence": "low", "reason": "offline: no rule matched",
            "shipment_ids": []}  # fmt: skip


def template_offer(text: str) -> dict[str, Any]:
    """Answers like the offer_intake agent: the offer template, else "no offer"."""
    found = read_by_template(text)
    if found is not None:
        return found.model_dump(mode="json")
    return {"is_offer": False, "amount_usd": None, "mc_number": None, "dot_number": None,
            "carrier_name": None, "contact_email": None, "contact_phone": None,
            "notes": None}  # fmt: skip


def fixed_extraction(payload: dict[str, Any]) -> Extractor:
    return lambda _text: payload


SCENARIOS: dict[str, Scenario] = {
    "shipper_desk": shipper_desk,
    "loadboard": loadboard,
    "negotiation": negotiation,
}
