"""The anthropic runtime's agent loop: approvals, policies, refusals, fallbacks."""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from pydantic import Field

from dispatch.config import AnthropicSettings, ClaudeModelConfig
from dispatch.flows.base import Decision
from dispatch.infra.audit import MemoryAuditLog
from dispatch.infra.idempotency import MemoryIdempotencyStore
from dispatch.policies import PolicySet
from dispatch.ports.base import Capability
from dispatch.runtime_anthropic.agent import AgentRun, ClaudeAgent
from dispatch.runtime_anthropic.client import (
    ClaudeRefusalError,
    ClaudeTruncatedError,
    request_params,
)
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import CallTool, Reply, Turn
from dispatch.tools import make_tool

SENT: list[dict[str, Any]] = []


async def send_offer(carrier: str, rate: Annotated[float, Field(description="USD")]) -> str:
    """Send a rate offer to a carrier."""
    SENT.append({"carrier": carrier, "rate": rate})
    return f"offer sent to {carrier} at {rate}"


async def lookup(carrier: str) -> str:
    """Look up a carrier."""
    return f"{carrier}: authority active"


OFFER = make_tool(send_offer, capability=Capability.SEND_MESSAGE, external=True)
LOOKUP = make_tool(lookup, capability=Capability.CARRIER_LOOKUP, external=False)

POLICIES = {
    "actions": {
        "send_offer": {
            "mode": "approve",
            "deny_if": [{"arg": "rate", "op": "gt", "value": 5000}],
            "auto_if": [{"arg": "rate", "op": "lte", "value": 500}],
        }
    }
}


@pytest.fixture(autouse=True)
def _clear() -> None:
    SENT.clear()


def offer_scenario(rate: float) -> Any:
    def scenario(turns: list[Turn]) -> CallTool | Reply:
        last = turns[-1]
        if last.kind == "user":
            return CallTool("send_offer", {"carrier": "Mock Carrier", "rate": rate})
        return Reply(f"[{'error' if last.is_error else 'ok'}] {last.text}")

    return scenario


def make_agent(
    api: FakeAnthropicAPI,
    *,
    policies: dict[str, Any] = POLICIES,
    tools: list[Any] | None = None,
    audit: MemoryAuditLog | None = None,
    idempotency: MemoryIdempotencyStore | None = None,
) -> ClaudeAgent:
    return ClaudeAgent(
        name="offers",
        system="You send offers.",
        tools=tools or [OFFER],
        client=api.client(),
        params=request_params(ClaudeModelConfig(), AnthropicSettings(), system=""),
        policies=PolicySet.model_validate(policies),
        audit=audit or MemoryAuditLog(),
        idempotency=idempotency or MemoryIdempotencyStore(),
    )


async def start(agent: ClaudeAgent) -> AgentRun:
    return await agent.run(agent.start("make an offer"), thread_id="t")


async def test_approval_pauses_then_runs_once() -> None:
    audit = MemoryAuditLog()
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api, audit=audit)
    run = await start(agent)
    assert run.status == "paused"
    assert [(p.name, p.args["rate"]) for p in run.pending] == [("send_offer", 900)]
    assert SENT == []  # nothing leaves the system before approval

    # the paused run survives serialization (it is stored between processes)
    stored = AgentRun.model_validate_json(run.model_dump_json())
    done = await agent.run(
        stored, thread_id="t", decisions={run.pending[0].id: Decision(type="approve")}
    )
    assert done.status == "done"
    assert SENT == [{"carrier": "Mock Carrier", "rate": 900}]
    assert done.final_text.startswith("[ok] offer sent")
    assert [e.event for e in audit.entries] == [
        "policy.decision",
        "approval.decision",
        "tool.executed",
    ]


async def test_echoed_blocks_are_exactly_what_the_api_returned() -> None:
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(450)})
    await start(make_agent(api))
    first, second = api.requests
    reply_blocks = second["messages"][1]["content"]
    assert [b["type"] for b in reply_blocks] == ["thinking", "tool_use"]
    assert set(reply_blocks[0]) == {"type", "thinking", "signature"}
    assert second["messages"][0] == first["messages"][0]


async def test_edit_runs_with_edited_args_and_tells_claude() -> None:
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api)
    run = await start(agent)
    edit = Decision(type="edit", args={"carrier": "Mock Carrier", "rate": 850})
    done = await agent.run(run, thread_id="t", decisions={run.pending[0].id: edit})
    assert SENT == [{"carrier": "Mock Carrier", "rate": 850}]
    result = api.requests[-1]["messages"][-1]["content"][0]
    assert "edited this call" in result["content"]
    assert done.status == "done"


async def test_invalid_edit_is_refused_and_changes_nothing() -> None:
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api)
    run = await start(agent)
    bad = Decision(type="edit", args={"carrier": "Mock Carrier", "rate": "lots"})
    with pytest.raises(Exception, match="invalid arguments"):
        await agent.run(run, thread_id="t", decisions={run.pending[0].id: bad})
    assert run.pending and SENT == []


async def test_edit_into_denied_range_is_blocked() -> None:
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api)
    run = await start(agent)
    edit = Decision(type="edit", args={"carrier": "Mock Carrier", "rate": 9000})
    done = await agent.run(run, thread_id="t", decisions={run.pending[0].id: edit})
    assert SENT == []
    assert "blocked by company policy" in done.final_text


async def test_reject_does_not_run() -> None:
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api)
    run = await start(agent)
    reject = Decision(type="reject", message="too high")
    done = await agent.run(run, thread_id="t", decisions={run.pending[0].id: reject})
    assert SENT == []
    assert done.final_text.startswith("[error]") and "too high" in done.final_text


async def test_decision_must_be_allowed_by_policy() -> None:
    policies = {
        "actions": {"send_offer": {"mode": "approve", "allowed_decisions": ["approve", "reject"]}}
    }
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    agent = make_agent(api, policies=policies)
    run = await start(agent)
    assert run.pending[0].allowed_decisions == ["approve", "reject"]
    edit = Decision(type="edit", args={"carrier": "Mock Carrier", "rate": 800})
    with pytest.raises(ValueError, match="not allowed"):
        await agent.run(run, thread_id="t", decisions={run.pending[0].id: edit})


async def test_deny_never_asks_a_human_and_auto_runs_directly() -> None:
    denied = await start(make_agent(FakeAnthropicAPI(scenarios={"*": offer_scenario(7000)})))
    assert denied.status == "done" and SENT == []
    auto = await start(make_agent(FakeAnthropicAPI(scenarios={"*": offer_scenario(450)})))
    assert auto.status == "done"
    assert SENT == [{"carrier": "Mock Carrier", "rate": 450}]


async def test_invalid_tool_input_is_returned_as_an_error() -> None:
    api = FakeAnthropicAPI(
        scenarios={
            "*": lambda turns: (
                CallTool("send_offer", {"carrier": "X"})
                if turns[-1].kind == "user"
                else Reply(turns[-1].text)
            )
        }
    )
    done = await start(make_agent(api))
    assert SENT == []
    assert "invalid arguments for send_offer" in done.final_text
    assert api.requests[-1]["messages"][-1]["content"][0]["is_error"] is True


async def test_parallel_calls_wait_for_approval_and_return_together() -> None:
    def respond(agent: str, body: dict[str, Any]) -> dict[str, Any] | None:
        if len(body["messages"]) > 1:
            return None  # second turn: default scenario reply
        return {
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig-par"},
                {
                    "type": "tool_use",
                    "id": "toolu_a",
                    "name": "lookup",
                    "input": {"carrier": "Mock"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_b",
                    "name": "send_offer",
                    "input": {"carrier": "Mock", "rate": 900},
                },
            ],
            "stop_reason": "tool_use",
        }

    api = FakeAnthropicAPI(scenarios={"*": lambda turns: Reply("done")}, responder=respond)
    agent = make_agent(api, tools=[LOOKUP, OFFER])
    run = await start(agent)
    assert run.status == "paused"
    assert list(run.results) == ["toolu_a"]  # the auto call already ran
    assert [p.id for p in run.pending] == ["toolu_b"]
    assert len(api.requests) == 1  # nothing is sent until the whole turn is resolved

    await agent.run(run, thread_id="t", decisions={"toolu_b": Decision(type="approve")})
    results = api.requests[-1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


async def test_refusal_is_an_error_and_no_tool_runs() -> None:
    def refuse(agent: str, body: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_x",
                    "name": "send_offer",
                    "input": {"carrier": "M", "rate": 1},
                }
            ],
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "cyber", "explanation": "declined"},
        }

    agent = make_agent(FakeAnthropicAPI(responder=refuse), policies={"default_external": "auto"})
    with pytest.raises(ClaudeRefusalError, match="cyber"):
        await start(agent)
    assert SENT == []


async def test_mid_output_fallback_drops_the_declined_models_blocks() -> None:
    def respond(agent: str, body: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": "claude-opus-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig-declined"},
                {"type": "text", "text": "Partial "},
                {
                    "type": "tool_use",
                    "id": "toolu_declined",
                    "name": "send_offer",
                    "input": {"carrier": "M", "rate": 1},
                },
                {
                    "type": "fallback",
                    "from": {"model": "claude-opus-5-5"},
                    "to": {"model": "claude-opus-5"},
                },
                {"type": "thinking", "thinking": "", "signature": "sig-fallback"},
                {"type": "text", "text": "answer from the fallback model"},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "iterations": [
                    {"type": "message", "input_tokens": 10, "output_tokens": 5},
                    {"type": "fallback_message", "input_tokens": 10, "output_tokens": 5},
                ]
            },
        }

    agent = make_agent(FakeAnthropicAPI(responder=respond), policies={"default_external": "auto"})
    run = await start(agent)
    echoed = run.messages[-1]["content"]
    assert [b["type"] for b in echoed] == ["text", "fallback", "thinking", "text"]
    assert echoed[1]["from"] == {"model": "claude-opus-5-5"}  # API field names, not SDK ones
    assert run.fallback_used
    assert SENT == []  # the declined model's tool call is never executed
    assert run.final_text == "Partial \nanswer from the fallback model"


async def test_truncated_turn_is_not_acted_on() -> None:
    def truncate(agent: str, body: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_t",
                    "name": "send_offer",
                    "input": {"carrier": "M", "rate": 1},
                }
            ],
            "stop_reason": "max_tokens",
        }

    agent = make_agent(FakeAnthropicAPI(responder=truncate), policies={"default_external": "auto"})
    with pytest.raises(ClaudeTruncatedError, match="max_tokens"):
        await start(agent)
    assert SENT == []


async def test_replayed_tool_call_is_not_executed_twice() -> None:
    store = MemoryIdempotencyStore()
    for _ in range(2):  # same thread + same tool call id, e.g. a retried run

        def respond(agent: str, body: dict[str, Any]) -> dict[str, Any] | None:
            if len(body["messages"]) > 1:
                return None
            call = {
                "type": "tool_use",
                "id": "toolu_same",
                "name": "send_offer",
                "input": {"carrier": "M", "rate": 400},
            }
            return {"content": [call], "stop_reason": "tool_use"}

        api = FakeAnthropicAPI(scenarios={"*": lambda turns: Reply("ok")}, responder=respond)
        await start(make_agent(api, idempotency=store))
    assert len(SENT) == 1


async def test_refusal_marks_the_flow_run_failed() -> None:
    from dispatch.flows.tender_graph import open_flow
    from tests.conftest import fixture_text, make_config, make_email

    def respond(agent: str, body: dict[str, Any]) -> dict[str, Any] | None:
        if agent != "shipper_desk":
            return None
        return {
            "content": [],
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "bio"},
        }

    api = FakeAnthropicAPI(responder=respond)
    cfg = make_config(agent_runtime="anthropic")
    async with open_flow(cfg, state_url="memory", anthropic_client=api.client()) as flow:
        outcome = await flow.start("r", make_email(fixture_text("tender_starred_anon.txt")))
        stored = await flow.status("r")
    assert outcome.status == "failed" and "bio" in (outcome.error or "")
    assert stored is not None and stored.status == "failed"


async def test_policy_sees_fields_the_tool_computes() -> None:
    async def verdict(args: Any) -> dict[str, Any]:
        return {"vetting_verdict": "fail"}

    tool = make_tool(
        send_offer, capability=Capability.SEND_MESSAGE, external=True, policy_args=verdict
    )
    policies = {
        "actions": {
            "send_offer": {
                "mode": "approve",
                "deny_if": [{"arg": "vetting_verdict", "op": "ne", "value": "pass"}],
            }
        }
    }
    audit = MemoryAuditLog()
    api = FakeAnthropicAPI(scenarios={"*": offer_scenario(900)})
    run = await start(make_agent(api, policies=policies, tools=[tool], audit=audit))
    assert run.status == "done"  # denied: nobody is asked
    assert SENT == []
    assert "blocked by company policy" in run.final_text
    assert audit.events("policy.decision")[0].data["mode"] == "deny"


async def test_call_cut_off_in_the_middle_is_not_repeated() -> None:
    def respond(agent: str, body: dict[str, Any]) -> dict[str, Any] | None:
        if len(body["messages"]) > 1:
            return None
        call = {
            "type": "tool_use",
            "id": "toolu_cut",
            "name": "send_offer",
            "input": {"carrier": "M", "rate": 400},
        }
        return {"content": [call], "stop_reason": "tool_use"}

    store = MemoryIdempotencyStore()
    store.begin("t:toolu_cut", action="send_offer")  # started, then the process died
    audit = MemoryAuditLog()
    api = FakeAnthropicAPI(scenarios={"*": lambda turns: Reply(turns[-1].text)}, responder=respond)
    run = await start(make_agent(api, idempotency=store, audit=audit))
    assert SENT == []
    assert "may already have happened" in run.final_text
    assert len(audit.events("action.in_doubt")) == 1
