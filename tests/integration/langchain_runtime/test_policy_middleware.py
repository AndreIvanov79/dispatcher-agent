"""Approve / edit / reject / deny / auto paths through a real create_agent loop."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from dispatch.infra.audit import MemoryAuditLog
from dispatch.infra.idempotency import MemoryIdempotencyStore
from dispatch.policies import PolicySet
from dispatch.runtime_langchain.middleware import policy_middleware
from dispatch.runtime_langchain.scripted import ScriptedChatModel

SENT: list[dict[str, Any]] = []


@tool(extras={}, return_direct=False)
async def send_offer(carrier: str, rate: float) -> str:
    """Send a rate offer to a carrier."""
    SENT.append({"carrier": carrier, "rate": rate})
    return f"offer sent to {carrier} at {rate}"


send_offer.metadata = {"external": True}


def _script(rate: float) -> Any:
    def script(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_offer",
                        "args": {"carrier": "Mock Carrier", "rate": rate},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        assert isinstance(last, ToolMessage)
        return AIMessage(content=f"[{last.status}] {last.content}")

    return script


def _agent(policies: dict[str, Any], rate: float, audit: MemoryAuditLog | None = None) -> Any:
    tools = [send_offer]
    return create_agent(
        model=ScriptedChatModel(script=_script(rate)),
        tools=tools,
        middleware=policy_middleware(
            PolicySet.model_validate(policies),
            tools,
            audit=audit or MemoryAuditLog(),
            idempotency=MemoryIdempotencyStore(),
        ),
        checkpointer=InMemorySaver(),
    )


APPROVE_UNDER_LIMIT = {
    "actions": {
        "send_offer": {
            "mode": "approve",
            "deny_if": [{"arg": "rate", "op": "gt", "value": 5000}],
            "auto_if": [{"arg": "rate", "op": "lte", "value": 500}],
        }
    }
}
CONFIG = {"configurable": {"thread_id": "t"}}


@pytest.fixture(autouse=True)
def _clear() -> None:
    SENT.clear()


async def _start(agent: Any) -> Any:
    result = await agent.ainvoke({"messages": [HumanMessage("make an offer")]}, CONFIG)
    return result.get("__interrupt__")


async def test_approval_pauses_then_runs_once() -> None:
    audit = MemoryAuditLog()
    agent = _agent(APPROVE_UNDER_LIMIT, 900, audit)
    interrupts = await _start(agent)
    assert interrupts and interrupts[0].value["name"] == "send_offer"
    assert SENT == []  # nothing leaves the system before approval
    result = await agent.ainvoke(Command(resume={interrupts[0].id: {"type": "approve"}}), CONFIG)
    assert SENT == [{"carrier": "Mock Carrier", "rate": 900}]
    assert "[success]" in result["messages"][-1].content
    assert [e.event for e in audit.entries] == ["policy.decision", "tool.executed"]


async def test_edit_runs_with_edited_args() -> None:
    agent = _agent(APPROVE_UNDER_LIMIT, 900)
    interrupts = await _start(agent)
    edit = {
        "type": "edit",
        "edited_action": {"name": "send_offer", "args": {"carrier": "Mock Carrier", "rate": 850}},
    }
    await agent.ainvoke(Command(resume={interrupts[0].id: edit}), CONFIG)
    assert SENT == [{"carrier": "Mock Carrier", "rate": 850}]


async def test_edit_into_denied_range_is_blocked() -> None:
    agent = _agent(APPROVE_UNDER_LIMIT, 900)
    interrupts = await _start(agent)
    edit = {
        "type": "edit",
        "edited_action": {"name": "send_offer", "args": {"carrier": "Mock Carrier", "rate": 9000}},
    }
    result = await agent.ainvoke(Command(resume={interrupts[0].id: edit}), CONFIG)
    assert SENT == []
    assert "blocked by company policy" in result["messages"][-1].content


async def test_reject_does_not_run() -> None:
    agent = _agent(APPROVE_UNDER_LIMIT, 900)
    interrupts = await _start(agent)
    reject = {"type": "reject", "message": "too high"}
    result = await agent.ainvoke(Command(resume={interrupts[0].id: reject}), CONFIG)
    assert SENT == []
    assert "too high" in result["messages"][-1].content


async def test_deny_never_asks_a_human() -> None:
    agent = _agent(APPROVE_UNDER_LIMIT, 7000)
    assert await _start(agent) is None
    assert SENT == []


async def test_auto_rule_runs_without_interrupt() -> None:
    agent = _agent(APPROVE_UNDER_LIMIT, 450)
    assert await _start(agent) is None
    assert SENT == [{"carrier": "Mock Carrier", "rate": 450}]


async def test_replayed_tool_call_is_not_executed_twice() -> None:
    store = MemoryIdempotencyStore()
    tools = [send_offer]
    policies = PolicySet.model_validate({"actions": {"send_offer": {"mode": "auto"}}})
    middleware = policy_middleware(policies, tools, audit=MemoryAuditLog(), idempotency=store)
    for _ in range(2):  # same thread + same tool call id, e.g. a retried run
        agent = create_agent(
            model=ScriptedChatModel(script=_script(400)),
            tools=tools,
            middleware=middleware,
            checkpointer=InMemorySaver(),
        )
        await agent.ainvoke({"messages": [HumanMessage("make an offer")]}, CONFIG)
    assert len(SENT) == 1


def _verdict(verdict: str) -> Any:
    async def compute(args: Any) -> dict[str, Any]:
        return {"vetting_verdict": verdict}  # e.g. read from the carrier's vetting record

    return compute


VETTED_ONLY = {
    "actions": {
        "send_offer": {
            "mode": "approve",
            "deny_if": [{"arg": "vetting_verdict", "op": "ne", "value": "pass"}],
        }
    }
}


def _computed_agent(verdict: str, audit: MemoryAuditLog) -> Any:
    tools = [send_offer]
    return create_agent(
        model=ScriptedChatModel(script=_script(900)),
        tools=tools,
        middleware=policy_middleware(
            PolicySet.model_validate(VETTED_ONLY),
            tools,
            audit=audit,
            idempotency=MemoryIdempotencyStore(),
            computers={"send_offer": _verdict(verdict)},
        ),
        checkpointer=InMemorySaver(),
    )


async def test_policy_sees_fields_the_tool_computes() -> None:
    audit = MemoryAuditLog()
    denied = _computed_agent("fail", audit)
    result = await denied.ainvoke({"messages": [HumanMessage("make an offer")]}, CONFIG)
    assert "__interrupt__" not in result  # denied before anyone is asked
    assert "blocked by company policy" in result["messages"][-1].content
    assert audit.events("policy.decision")[0].data["mode"] == "deny"

    allowed = _computed_agent("pass", MemoryAuditLog())
    assert (await _start(allowed))[0].value["name"] == "send_offer"
    assert SENT == []


async def test_call_cut_off_in_the_middle_is_not_repeated() -> None:
    store = MemoryIdempotencyStore()
    store.begin("t:call_1", action="send_offer")  # started, then the process died
    audit = MemoryAuditLog()
    tools = [send_offer]
    policies = PolicySet.model_validate({"actions": {"send_offer": {"mode": "auto"}}})
    agent = create_agent(
        model=ScriptedChatModel(script=_script(400)),
        tools=tools,
        middleware=policy_middleware(policies, tools, audit=audit, idempotency=store),
        checkpointer=InMemorySaver(),
    )
    result = await agent.ainvoke({"messages": [HumanMessage("make an offer")]}, CONFIG)
    assert SENT == []
    assert "may already have happened" in result["messages"][-1].content
    assert [e.event for e in audit.events("action.in_doubt")] == ["action.in_doubt"]
