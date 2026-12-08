"""Runtime-neutral run model: approvals, decisions and outcomes.

UIs (CLI, Telegram, web) see only these types, so the same approval queue works
whichever runtime the agents use.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DecisionType = Literal["approve", "edit", "reject"]


class ApprovalRequest(BaseModel):
    id: str
    action: str
    args: dict[str, Any]
    description: str
    allowed_decisions: list[str] = Field(default_factory=lambda: ["approve", "edit", "reject"])


class Decision(BaseModel):
    type: DecisionType
    args: dict[str, Any] | None = Field(default=None, description="Full arguments for 'edit'")
    message: str | None = Field(default=None, description="Reason for 'reject'")


class RunOutcome(BaseModel):
    thread_id: str
    runtimes: dict[str, str] = Field(default_factory=dict, description="agent → runtime")
    status: Literal["paused", "finished", "failed"]
    approvals: list[ApprovalRequest] = Field(default_factory=list)
    values: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
