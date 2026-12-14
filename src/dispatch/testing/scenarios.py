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
_TRUCK_ID = re.compile(r"\bav_[0-9a-f]+\b")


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


def _load_id(turns: list[Turn], pattern: re.Pattern[str] = _LOAD_ID) -> str:
    for turn in turns:
        if turn.kind == "user" and (found := pattern.search(turn.text)):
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


def negotiation(turns: list[Turn]) -> Action:
    """Does what `list_offers` says is the next step: the negotiation agent's prompt,
    and the whole of the `rules` mode (no model)."""
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("list_offers", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "list_offers" and not last.is_error:
        step = json.loads(last.text)["next_step"]
        if step["tool_args"]:
            return CallTool(step["action"], step["tool_args"])
        return Reply(f"{step['action'].capitalize()}: {step['why']}.")
    if last.kind == "tool_result":
        return _finish(last, "Done: {name}.", "Not done")
    raise ValueError(f"unexpected turn {last.kind}")


def fits_truck(load: dict[str, Any], limits: dict[str, Any]) -> bool:
    """The truck dispatch prompt's limits, read off `list_candidates`."""
    trailer, length = limits.get("trailer_ft"), load.get("length_ft")
    weight = load.get("weight_lbs")
    return (
        load.get("equipment") == limits["equipment"]
        and not (trailer and length and length > trailer)
        and not (weight and weight > limits["max_weight_lbs"])
        and load.get("delivers_to_state") not in limits["avoid_states"]
        and (load.get("deadhead_miles") or 0) <= limits["max_deadhead_miles"]
        and "deadhead_miles" in load
        and load.get("makes_pickup") is True
        and load.get("makes_delivery") is True
        and load.get("broker_authority") in ("authority active", "not checked")
        and load.get("rpm") is not None
        and load["rpm"] >= limits["min_rpm"]
    )


def truck_dispatch_by(
    choose: Callable[[dict[str, Any]], list[dict[str, Any]]],
) -> Scenario:
    """A dispatch agent that lists the loads, chooses with `choose` (the view → the
    loads, best first) and proposes them."""

    def scenario(turns: list[Turn]) -> Action:
        truck, last = _load_id(turns, _TRUCK_ID), turns[-1]
        if last.kind == "user":
            return CallTool("list_candidates", {"availability_id": truck})
        if last.kind == "tool_result" and last.name == "list_candidates" and not last.is_error:
            view = json.loads(last.text)
            chosen = choose(view)[: view["pick_up_to"]]
            picks = [{"match_id": c["match_id"], "why": _why(c)} for c in chosen]
            return CallTool("propose_shortlist", {"availability_id": truck, "picks": picks})
        if last.kind == "tool_result":
            return _finish(last, "{content}", "Not proposed")
        raise ValueError(f"unexpected turn {last.kind}")

    return scenario


def _why(load: dict[str, Any]) -> str:
    pays = load.get("all_in_rpm")
    return f"{load['lane']}: ${pays:.2f}/mi all-in" if pays is not None else load["lane"]


def careful_choice(view: dict[str, Any]) -> list[dict[str, Any]]:
    """What fits the truck, the best all-in $/mile first (the offline dispatch agent)."""
    fits = [load for load in view["loads"] if fits_truck(load, view["limits"])]
    return sorted(fits, key=lambda load: (-load["all_in_rpm"], load["match_id"]))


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
    "truck_dispatch": truck_dispatch_by(careful_choice),
}
