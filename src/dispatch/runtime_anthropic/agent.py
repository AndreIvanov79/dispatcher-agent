"""Tool-use agent on the Messages API with policy checks and resumable approvals.

Why a hand-written loop rather than the SDK's tool runner: an approval can take
hours and arrive in another process (Telegram, web). The whole loop state, the
conversation and the calls waiting for a decision, is a serializable `AgentRun`
that the LangGraph flow keeps in its checkpointed state between a pause and a resume.

Per tool call, in the order Claude made them:
    validate input → policy: DENY → error result
                             AUTO → run now
                             APPROVE → wait for a dispatcher (the run pauses)
All results of one turn go back together, in the next user message.

The conversation is append-only. A dispatcher's edit is not written into Claude's
earlier `tool_use` block (that would break the thinking blocks bound to it); the
tool result says which arguments actually ran.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

from dispatch.flows.base import Decision
from dispatch.infra.audit import AuditSink
from dispatch.infra.idempotency import IdempotencyStore, InDoubtError
from dispatch.policies import Mode, PolicySet
from dispatch.runtime_anthropic.client import (
    check_stop,
    echo_blocks,
    served_by_fallback,
    stream_message,
    tool_params,
)
from dispatch.tools import Tool, ToolError
from dispatch.tools.base import policy_view

log = logging.getLogger(__name__)


class PendingCall(BaseModel):
    id: str  # the tool_use id; also the approval id
    name: str
    args: dict[str, Any]
    description: str
    allowed_decisions: list[str]


class AgentRun(BaseModel):
    """Everything needed to continue an agent run, in any process."""

    agent: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    turn: list[str] = Field(default_factory=list)  # tool_use ids of the open turn, in order
    results: dict[str, dict[str, Any]] = Field(default_factory=dict)  # tool_use id → result
    pending: list[PendingCall] = Field(default_factory=list)
    status: Literal["running", "paused", "done"] = "running"
    final_text: str = ""
    model_calls: int = 0
    tool_calls: int = 0
    usage: dict[str, int] = Field(default_factory=dict)
    fallback_used: bool = False


def _result(call_id: str, content: str, *, error: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    if error:
        block["is_error"] = True
    return block


def _add_usage(run: AgentRun, usage: Any) -> None:
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ):
        value = getattr(usage, key, None)
        if value:
            run.usage[key] = run.usage.get(key, 0) + value


@dataclass
class ClaudeAgent:
    name: str
    system: str
    tools: list[Tool]
    client: AsyncAnthropic
    params: dict[str, Any]  # model, effort, thinking, betas... from client.request_params
    policies: PolicySet
    audit: AuditSink
    idempotency: IdempotencyStore
    max_model_calls: int = 12
    max_tool_calls: int = 20
    _by_name: dict[str, Tool] = field(init=False, repr=False)
    _tool_params: list[dict[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._by_name = {t.name: t for t in self.tools}
        self._tool_params = tool_params(self.tools)
        self.params = {**self.params, "system": self.system}

    def start(self, task: str) -> AgentRun:
        return AgentRun(agent=self.name, messages=[{"role": "user", "content": task}])

    async def run(
        self, run: AgentRun, *, thread_id: str, decisions: Mapping[str, Decision] | None = None
    ) -> AgentRun:
        """Advance until the agent finishes or pauses for approval."""
        run = run.model_copy(deep=True)
        if decisions:
            await self._apply_decisions(run, thread_id, decisions)
        if run.pending:
            run.status = "paused"
            return run
        if run.turn:
            self._close_turn(run)

        while True:
            if run.model_calls >= self.max_model_calls:
                run.status, run.final_text = "done", "Stopped: model call limit reached."
                return run
            message = await stream_message(
                self.client, self.params, messages=run.messages, tools=self._tool_params
            )
            run.model_calls += 1
            _add_usage(run, message.usage)
            run.fallback_used = run.fallback_used or served_by_fallback(message)
            check_stop(self.name, message)  # refusal / truncation: never act on this turn

            content = echo_blocks(message.content)
            run.messages.append({"role": "assistant", "content": content})
            if message.stop_reason == "pause_turn":
                continue
            calls = [b for b in content if b["type"] == "tool_use"]
            if message.stop_reason != "tool_use" or not calls:
                run.status = "done"
                run.final_text = "\n".join(b["text"] for b in content if b["type"] == "text")
                return run

            run.turn = [c["id"] for c in calls]
            for call in calls:
                await self._handle_call(run, thread_id, call)
            if run.pending:
                run.status = "paused"
                return run
            self._close_turn(run)

    # --- one tool call ---------------------------------------------------------------

    async def _handle_call(self, run: AgentRun, thread_id: str, call: dict[str, Any]) -> None:
        call_id, name, args = call["id"], call["name"], call.get("input") or {}
        tool = self._by_name.get(name)
        if tool is None:
            run.results[call_id] = _result(call_id, f"Unknown tool '{name}'.", error=True)
            return
        try:
            tool.validate(args)
        except ToolError as exc:  # inputs stream eagerly, so they are validated here
            run.results[call_id] = _result(call_id, str(exc), error=True)
            return
        view = await policy_view(tool, args)
        decision = self.policies.decide(name, view, external=tool.external)
        self.audit.record(
            "policy.decision",
            agent=self.name,
            tool=name,
            tool_call_id=call_id,
            mode=decision.mode.value,
            reason=decision.reason,
            args=args,
        )
        if decision.mode is Mode.DENY:
            run.results[call_id] = _result(
                call_id, self._blocked(name, decision.reason), error=True
            )
        elif decision.mode is Mode.APPROVE:
            policy = self.policies.policy_for(name, external=tool.external)
            shown = json.dumps(args, ensure_ascii=False, default=str)
            run.pending.append(
                PendingCall(
                    id=call_id,
                    name=name,
                    args=args,
                    description=f"Approval needed: {name}({shown}). Policy: {decision.reason}.",
                    allowed_decisions=[d for d in policy.allowed_decisions if d != "respond"],
                )
            )
        else:
            run.results[call_id] = await self._execute(run, thread_id, tool, call_id, args)

    async def _execute(
        self,
        run: AgentRun,
        thread_id: str,
        tool: Tool,
        call_id: str,
        args: dict[str, Any],
        *,
        note: str | None = None,
    ) -> dict[str, Any]:
        key = f"{thread_id}:{call_id}" if tool.external else None
        if key:
            claim = self.idempotency.begin(key, action=tool.name, load_id=args.get("load_id"))
            if claim.state == "done":
                self.audit.record("tool.replayed", agent=self.name, tool=tool.name, key=key)
                replayed: dict[str, Any] = json.loads(claim.result or "{}")
                return replayed
            if claim.state == "in_doubt":
                self.audit.record(
                    "action.in_doubt", agent=self.name, tool=tool.name, key=key, args=args
                )
                text = f"{InDoubtError(tool.name)} Do not retry it; tell the dispatcher."
                return _result(call_id, text, error=True)
        if run.tool_calls >= self.max_tool_calls:
            limited = _result(call_id, "Tool call limit reached; finish now.", error=True)
            if key:  # answered without running: a replay gives the same answer
                self.idempotency.finish(key, json.dumps(limited))
            return limited
        run.tool_calls += 1
        try:
            content, error = await tool.run(args), False
        except ToolError as exc:
            content, error = str(exc), True
        if note:
            content = f"{note}\n\n{content}"
        result = _result(call_id, content, error=error)
        if key:
            self.idempotency.finish(key, json.dumps(result))
            self.audit.record(
                "tool.executed", agent=self.name, tool=tool.name, key=key, error=error, args=args
            )
        return result

    # --- approvals -------------------------------------------------------------------

    async def _apply_decisions(
        self, run: AgentRun, thread_id: str, decisions: Mapping[str, Decision]
    ) -> None:
        pending = {p.id: p for p in run.pending}
        unknown = set(decisions) - set(pending)
        if unknown:
            raise ValueError(f"no pending approval with id {', '.join(sorted(unknown))}")
        # Check every decision before acting on any, so a bad one changes nothing.
        for call_id, decision in decisions.items():
            call = pending[call_id]
            if decision.type not in call.allowed_decisions:
                raise ValueError(f"'{decision.type}' is not allowed for {call.name}")
            if decision.type == "edit":
                self._by_name[call.name].validate(decision.args or {})  # ToolError → caller

        for call_id, decision in decisions.items():
            call = pending.pop(call_id)
            tool = self._by_name[call.name]
            self.audit.record(
                "approval.decision",
                agent=self.name,
                tool=call.name,
                tool_call_id=call_id,
                decision=decision.type,
                message=decision.message,
                args=decision.args,
            )
            if decision.type == "approve":
                run.results[call_id] = await self._execute(run, thread_id, tool, call_id, call.args)
            elif decision.type == "reject":
                reason = f": {decision.message}" if decision.message else ""
                run.results[call_id] = _result(
                    call_id,
                    f"A dispatcher rejected this action{reason}. It was not executed. "
                    "Do not retry it; report what happened.",
                    error=True,
                )
            else:
                args = decision.args or {}
                view = await policy_view(tool, args)
                verdict = self.policies.decide(call.name, view, external=tool.external)
                if verdict.mode is Mode.DENY:  # an edit cannot get around a deny rule
                    run.results[call_id] = _result(
                        call_id, self._blocked(call.name, verdict.reason), error=True
                    )
                    continue
                shown = json.dumps(args, ensure_ascii=False, default=str)
                note = (
                    "A dispatcher edited this call before it ran. It was executed with "
                    f"these arguments instead of yours: {shown}. Do not repeat the original call."
                )
                run.results[call_id] = await self._execute(
                    run, thread_id, tool, call_id, args, note=note
                )
        run.pending = list(pending.values())

    def _close_turn(self, run: AgentRun) -> None:
        run.messages.append({"role": "user", "content": [run.results[i] for i in run.turn]})
        run.turn, run.results, run.status = [], {}, "running"

    @staticmethod
    def _blocked(name: str, reason: str) -> str:
        return (
            f"Action '{name}' was blocked by company policy ({reason}). It was not executed. "
            "Do not retry it; tell the dispatcher what you wanted to do."
        )
