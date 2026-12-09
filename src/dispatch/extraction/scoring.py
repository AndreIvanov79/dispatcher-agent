"""Field-level accuracy of an extraction against a golden answer.

Every scored field counts once: top-level fields, each expected reference, and each
field of each stop (stops are compared in order). A null that should be null is
correct, a value invented where the email has none is wrong. Free text the model
paraphrases (special instructions, its own low-confidence list) is not scored.

Strings compare after case folding and whitespace cleanup; names (customer,
facility, commodity) also match when one contains the other ("Northwind Logistics"
vs "Northwind Logistics, MC 000001"). Phones compare by digits, money to the cent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from dispatch.extraction.schema import ExtractedLoad

TOP_FIELDS = (
    "document_type", "customer_name", "shipment_id", "equipment", "commodity", "weight_lbs",
    "linehaul_rate_usd", "response_required_by_local", "response_timezone",
)  # fmt: skip
STOP_FIELDS = (
    "type", "facility_account", "facility_name", "address_line", "city", "state",
    "postal_code", "phone", "appointment_local", "timezone",
)  # fmt: skip
LOOSE = {"customer_name", "facility_name", "commodity"}


@dataclass
class Score:
    correct: int = 0
    total: int = 0
    misses: list[tuple[str, Any, Any]] = field(default_factory=list)  # (field, expected, got)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 1.0

    def add(self, other: Score) -> Score:
        return Score(self.correct + other.correct, self.total + other.total,
                     [*self.misses, *other.misses])  # fmt: skip


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        text = " ".join(value.casefold().split()).strip(" .,;:")
        return text or None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def same(name: str, expected: Any, got: Any) -> bool:
    if name == "phone" and expected and got:
        return re.sub(r"\D", "", str(expected))[-10:] == re.sub(r"\D", "", str(got))[-10:]
    if name == "linehaul_rate_usd" and expected is not None and got is not None:
        return abs(float(expected) - float(got)) < 0.005
    e, g = _norm(expected), _norm(got)
    if e == g:
        return True
    if name in LOOSE and isinstance(e, str) and isinstance(g, str):
        return e in g or g in e
    return False


def score(got: ExtractedLoad, expected: dict[str, Any]) -> Score:
    result = Score()
    data = got.model_dump(mode="json")

    def check(path: str, name: str, exp: Any, actual: Any) -> None:
        result.total += 1
        if same(name, exp, actual):
            result.correct += 1
        else:
            result.misses.append((path, exp, actual))

    for name in TOP_FIELDS:
        check(name, name, expected.get(name), data.get(name))

    got_refs = {(_norm(r["name"]), _norm(r["value"])) for r in data["references"]}
    got_values = {v for _, v in got_refs}
    for ref in expected.get("references", []):
        # the value matters; the label models choose ("po", "PO #") varies
        key = _norm(ref["value"])
        check(f"references[{ref['name']}]", "reference", key, key if key in got_values else None)

    exp_stops, got_stops = expected.get("stops", []), data["stops"]
    for i, exp_stop in enumerate(exp_stops):
        if i >= len(got_stops):  # a missing stop: every field of it is wrong
            result.total += len(STOP_FIELDS)
            result.misses += [(f"stops[{i + 1}].{n}", exp_stop.get(n), "missing stop")
                              for n in STOP_FIELDS]  # fmt: skip
            continue
        for name in STOP_FIELDS:
            check(f"stops[{i + 1}].{name}", name, exp_stop.get(name), got_stops[i].get(name))
    for i in range(len(exp_stops), len(got_stops)):
        check(f"stops[{i + 1}]", "stop", None, "unexpected stop")
    return result
