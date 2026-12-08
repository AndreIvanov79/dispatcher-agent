"""LangChain agent middleware: tenant policies on tool calls, plus run limits.

Stack built by `policy_middleware()` (outermost first):

1. `HumanInTheLoopMiddleware` (LangChain built-in, per_call mode): pauses with
   `interrupt()` when the policy says APPROVE. Using the built-in keeps the
   interrupt format compatible with LangGraph Studio / Agent Chat UI.
2. `PolicyGuardMiddleware`: blocks DENY. It runs after the human review, so it
   also checks arguments a reviewer edited.
3. `IdempotencyMiddleware`: replays the recorded result of an external action
   that already ran for this thread and tool call.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
    ModelCallLimitMiddleware,
    ModelRefusalMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from dispatch.infra.audit import AuditSink, MemoryAuditLog
from dispatch.infra.idempotency import IdempotencyStore, MemoryIdempotencyStore
from dispatch.policies.engine import Mode, PolicySet

ToolResult = ToolMessage | Command[Any]


def external_tool_names(tools: Sequence[BaseTool]) -> set[str]:
    return {t.name for t in tools if (t.metadata or {}).get("external")}


class PolicyGuardMiddleware(AgentMiddleware):
    """Deny tool calls that the policy forbids; record every decision."""

    def __init__(self, policies: PolicySet, external: set[str], audit: AuditSink) -> None:
        super().__init__()
        self.policies = policies
        self.external = external
        self.audit = audit

    def _check(self, request: ToolCallRequest) -> ToolMessage | None:
        call = request.tool_call
        name = call["name"]
        decision = self.policies.decide(name, call["args"], external=name in self.external)
        self.audit.record(
            "policy.decision",
            tool=name,
            tool_call_id=call["id"],
            mode=decision.mode.value,
            reason=decision.reason,
            args=call["args"],
        )
        if decision.mode is not Mode.DENY:
            return None
        return ToolMessage(
            content=(
                f"Action '{name}' was blocked by company policy ({decision.reason}). "
                "It was not executed. Do not retry it; tell the dispatcher what you wanted to do."
            ),
            tool_call_id=call["id"],
            name=name,
            status="error",
        )

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        return self._check(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    ) -> ToolResult:
        return self._check(request) or await handler(request)


class IdempotencyMiddleware(AgentMiddleware):
    """Run each external tool call at most once per thread."""

    def __init__(self, store: IdempotencyStore, external: set[str], audit: AuditSink) -> None:
        super().__init__()
        self.store = store
        self.external = external
        self.audit = audit

    @staticmethod
    def _key(request: ToolCallRequest) -> str | None:
        config = getattr(request.runtime, "config", None) or {}
        thread_id = config.get("configurable", {}).get("thread_id")
        if thread_id is None:
            return None  # no checkpointer → no resumes → nothing to deduplicate
        return f"{thread_id}:{request.tool_call['id']}"

    def _replay(self, request: ToolCallRequest, key: str | None) -> ToolMessage | None:
        if key is None or request.tool_call["name"] not in self.external:
            return None
        cached = self.store.get(key)
        if cached is None:
            return None
        self.audit.record("tool.replayed", tool=request.tool_call["name"], key=key)
        data = json.loads(cached)
        return ToolMessage(
            content=data["content"],
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status=data["status"],
        )

    def _remember(self, request: ToolCallRequest, key: str | None, result: ToolResult) -> None:
        if key is None or request.tool_call["name"] not in self.external:
            return
        if isinstance(result, ToolMessage):
            payload = {"content": result.content, "status": result.status}
            self.store.put(key, json.dumps(payload, default=str))
            self.audit.record(
                "tool.executed",
                tool=request.tool_call["name"],
                key=key,
                status=result.status,
                args=request.tool_call["args"],
            )

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        key = self._key(request)
        if (cached := self._replay(request, key)) is not None:
            return cached
        result = handler(request)
        self._remember(request, key, result)
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    ) -> ToolResult:
        key = self._key(request)
        if (cached := self._replay(request, key)) is not None:
            return cached
        result = await handler(request)
        self._remember(request, key, result)
        return result


def _describe(policies: PolicySet, name: str) -> Callable[..., str]:
    def description(tool_call: Any, state: Any, runtime: Any) -> str:
        return approval_description(policies, name, tool_call["args"])

    return description


def policy_middleware(
    policies: PolicySet,
    tools: Sequence[BaseTool],
    *,
    audit: AuditSink | None = None,
    idempotency: IdempotencyStore | None = None,
) -> list[AgentMiddleware]:
    """Build the policy enforcement stack for one agent's tools."""
    audit = audit or MemoryAuditLog()
    external = external_tool_names(tools)
    interrupt_on: dict[str, bool | InterruptOnConfig] = {}
    for name in sorted(external):
        policy = policies.policy_for(name, external=True)

        def needs_approval(request: ToolCallRequest, _name: str = name) -> bool:
            args = request.tool_call["args"]
            return policies.decide(_name, args, external=True).mode is Mode.APPROVE

        interrupt_on[name] = InterruptOnConfig(
            allowed_decisions=list(policy.allowed_decisions),
            description=_describe(policies, name),
            when=needs_approval,
        )
    return [
        HumanInTheLoopMiddleware(interrupt_on=interrupt_on, interrupt_mode="per_call"),
        PolicyGuardMiddleware(policies, external, audit),
        IdempotencyMiddleware(idempotency or MemoryIdempotencyStore(), external, audit),
    ]


def guard_middleware(*, model_calls: int, tool_calls: int) -> list[AgentMiddleware[Any, Any, Any]]:
    """Cost/loop limits per run; a refusal block is an error, not a final answer."""
    return [
        ModelCallLimitMiddleware(run_limit=model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=tool_calls, exit_behavior="continue"),
        ModelRefusalMiddleware(),
    ]


def approval_description(policies: PolicySet, name: str, args: dict[str, Any]) -> str:
    decision = policies.decide(name, args, external=True)
    shown = json.dumps(args, ensure_ascii=False, default=str)
    return f"Approval needed: {name}({shown}). Policy: {decision.reason}."
