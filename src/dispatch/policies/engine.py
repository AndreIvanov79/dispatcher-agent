"""Policy engine.

Policies are data (YAML/DB per tenant), evaluated in code at the tool layer.
Rules are structured comparisons on tool arguments; there is deliberately no
expression language or `eval`, so a policy file can never execute code.

Evaluation order for an action:
1. any `deny_if` rule matches        → DENY
2. mode is APPROVE and every `auto_if` rule matches (and there is at least one) → AUTO
3. otherwise                         → the action's `mode`

Actions without an explicit policy fall back to `default_external` (tools with
side effects outside the system) or `default_internal`.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecisionType = Literal["approve", "edit", "reject", "respond"]


class Mode(StrEnum):
    AUTO = "auto"
    APPROVE = "approve"
    DENY = "deny"


Op = Literal["eq", "ne", "lt", "lte", "gt", "gte", "in", "not_in", "exists", "missing"]


def _get_path(data: Any, path: str) -> tuple[bool, Any]:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _as_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arg: str = Field(description="Dotted path into the tool arguments, e.g. 'rate'")
    op: Op
    value: Any = None

    def matches(self, args: dict[str, Any]) -> bool:
        present, actual = _get_path(args, self.arg)
        if self.op == "exists":
            return present and actual is not None
        if self.op == "missing":
            return not present or actual is None
        if not present:
            return False
        if self.op in ("in", "not_in"):
            options = self.value if isinstance(self.value, list) else [self.value]
            inside = actual in options or str(actual) in {str(o) for o in options}
            return inside if self.op == "in" else not inside
        if self.op in ("eq", "ne"):
            a, b = _as_decimal(actual), _as_decimal(self.value)
            equal = a == b if a is not None and b is not None else actual == self.value
            return equal if self.op == "eq" else not equal
        a, b = _as_decimal(actual), _as_decimal(self.value)
        if a is None or b is None:
            return False
        return {"lt": a < b, "lte": a <= b, "gt": a > b, "gte": a >= b}[self.op]

    def describe(self) -> str:
        return f"{self.arg} {self.op} {self.value!r}"


_DEFAULT_DECISIONS: tuple[DecisionType, ...] = ("approve", "edit", "reject")


class ActionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Mode = Mode.APPROVE
    deny_if: list[Rule] = Field(default_factory=list)
    auto_if: list[Rule] = Field(default_factory=list)
    allowed_decisions: list[DecisionType] = Field(default_factory=lambda: list(_DEFAULT_DECISIONS))
    description: str | None = None


class PolicyDecision(BaseModel):
    mode: Mode
    reason: str


class PolicySet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_external: Mode = Mode.APPROVE
    default_internal: Mode = Mode.AUTO
    actions: dict[str, ActionPolicy] = Field(default_factory=dict)

    def policy_for(self, action: str, *, external: bool) -> ActionPolicy:
        if action in self.actions:
            return self.actions[action]
        return ActionPolicy(mode=self.default_external if external else self.default_internal)

    def decide(self, action: str, args: dict[str, Any], *, external: bool) -> PolicyDecision:
        policy = self.policy_for(action, external=external)
        for rule in policy.deny_if:
            if rule.matches(args):
                return PolicyDecision(
                    mode=Mode.DENY, reason=f"deny rule matched: {rule.describe()}"
                )
        if (
            policy.mode is Mode.APPROVE
            and policy.auto_if
            and all(rule.matches(args) for rule in policy.auto_if)
        ):
            rules = ", ".join(r.describe() for r in policy.auto_if)
            return PolicyDecision(mode=Mode.AUTO, reason=f"auto rules matched: {rules}")
        source = "explicit policy" if action in self.actions else "default policy"
        return PolicyDecision(mode=policy.mode, reason=f"{source}: {policy.mode.value}")
