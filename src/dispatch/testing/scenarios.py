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


def _result(turns: list[Turn], name: str) -> dict[str, Any]:
    turn = next(t for t in reversed(turns) if t.kind == "tool_result" and t.name == name)
    data: dict[str, Any] = json.loads(turn.text)
    return data


def _finish(last: Turn, ok: str, failed: str) -> Reply:
    if last.is_error:
        return Reply(f"{failed}: {last.text}")
    return Reply(ok.format(name=last.name, content=last.text))


def shipper_desk(turns: list[Turn]) -> Action:
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("get_load", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_load" and not last.is_error:
        return CallTool("get_market_rate", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_market_rate" and not last.is_error:
        sell = Decimal(str(_result(turns, "get_load")["rates"]["sell_rate"] or 0))
        if sell >= Decimal(str(json.loads(last.text)["total_low"])):
            return CallTool("accept_tender", {"load_id": load_id})
        return CallTool("decline_tender", {"load_id": load_id, "reason": "rate below market"})
    if last.kind == "tool_result":
        return _finish(last, "Done: {name}.", "Not done")
    raise ValueError(f"unexpected turn {last.kind}")


def loadboard(turns: list[Turn]) -> Action:
    load_id, last = _load_id(turns), turns[-1]
    if last.kind == "user":
        return CallTool("get_load", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_load" and not last.is_error:
        return CallTool("get_market_rate", {"load_id": load_id})
    if last.kind == "tool_result" and last.name == "get_market_rate" and not last.is_error:
        cap = Decimal(str(_result(turns, "get_load")["rates"]["sell_rate"] or 0)) * Decimal("0.9")
        avg = Decimal(str(json.loads(last.text)["total_avg"]))
        rate = min(avg, cap).quantize(Decimal("1"), ROUND_HALF_UP)
        return CallTool("post_load", {"load_id": load_id, "rate": float(rate)})
    if last.kind == "tool_result":
        return _finish(last, "Posted: {content}", "Not posted")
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
    ("carrier_message", ("truck available", "trucks available", "my driver", "our driver")),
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


def fixed_extraction(payload: dict[str, Any]) -> Extractor:
    return lambda _text: payload


SCENARIOS: dict[str, Scenario] = {"shipper_desk": shipper_desk, "loadboard": loadboard}
