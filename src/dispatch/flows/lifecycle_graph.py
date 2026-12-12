"""A load's own run, brokered side: one thread per load (`tenant:load:<id>`).

    price → shipper_desk ─(accepted)→ loadboard ─(posted)→ wait: offer → vet → negotiation
                         ├─(declined)→ END    └─(not posted)→ wait: post_again → loadboard
                         └─(no decision)→ wait: decide_again → price (afresh)

    negotiation ─(booked)→ wait: rate_con_signed | dispatched → dispatched → END
                └─(not yet: countered, or waiting for better)→ wait: offer (afresh)

It starts when an email brings a brokered tender (the inbound graph hands over) and
can last days. A `wait` step pauses on `interrupt()` until the worker delivers an
event the step names: an offer, a reply, a dispatcher's "decide again". Nobody is
asked to approve a wait. Approvals inside agent steps pause the run as before.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from dispatch.domain import LoadStatus
from dispatch.domain.status import ON_THE_BOARDS
from dispatch.flows import tender
from dispatch.flows.agent_steps import AgentResult, AgentStep, AgentSteps, merge_runs
from dispatch.negotiation import judge, next_step
from dispatch.vetting import vet_offers

LOAD_VALUES = (
    "load_id",
    "tender_decision",
    "desk_summary",
    "posting_summary",
    "negotiation_summary",
    "last_event",
)
EVENT = "event"  # interrupt type of a wait


class LoadState(TypedDict, total=False):
    load_id: str
    tender_decision: str | None
    desk_summary: str | None
    posting_summary: str | None
    negotiation_summary: str | None
    expected_step: dict[str, Any] | None  # the rules' next step, taken before the agent ran
    last_event: dict[str, Any] | None  # the event that ended the latest wait
    # anthropic runtime: agent name → AgentRun (JSON), and decisions waiting for it
    claude_runs: Annotated[dict[str, Any], merge_runs]
    claude_decisions: Annotated[dict[str, Any], merge_runs]


def load_thread_id(tenant_id: str, load_id: str) -> str:
    return f"{tenant_id}:load:{load_id}"


def is_load_thread(thread_id: str) -> bool:
    return ":load:" in thread_id


def is_wait(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == EVENT


def wait_for(*kinds: str, again: str | None = None) -> Any:
    """A step that waits for one of `kinds`. `again`: an agent that runs afresh
    after the wait (its earlier conversation is dropped)."""

    async def wait(state: LoadState) -> LoadState:
        event = interrupt({"type": EVENT, "waiting_for": list(kinds), "load_id": state["load_id"]})
        update: LoadState = {"last_event": event}
        if again:
            update["claude_runs"] = {again: None}
            update["claude_decisions"] = {again: {}}
        return update

    return wait


# (load id, a key it is said once under, text): a notice to the load's dispatcher
Alert = Callable[[str, str, str], Awaitable[None]]


async def _no_alert(load_id: str, key: str, text: str) -> None:
    return None


def build_lifecycle(
    ctx: tender.TenderContext,
    steps: AgentSteps,
    checkpointer: BaseCheckpointSaver | None,
    alert: Alert = _no_alert,
) -> Any:
    storage = ctx.providers.storage

    async def price(state: LoadState) -> LoadState:
        await tender.price(ctx, state["load_id"])
        return {}

    async def finish_desk(state: LoadState, result: AgentResult) -> LoadState:
        decision = await tender.tender_decision(ctx, state["load_id"])
        return {"tender_decision": decision, "desk_summary": result.text}

    async def finish_post(state: LoadState, result: AgentResult) -> LoadState:
        return {"posting_summary": result.text}

    async def finish_negotiation(state: LoadState, result: AgentResult) -> LoadState:
        """In agent mode the agent's move is judged by the rules: written to the audit,
        and told to the dispatcher when it is not what the rules chose. (In rules mode
        the move is the rules'.)"""
        update: LoadState = {"negotiation_summary": result.text}
        if ctx.config.negotiation.mode != "agent":
            return update
        load = await storage.get(state["load_id"])
        expected = state.get("expected_step") or next_step(load).as_dict(load.id)
        verdict = judge(expected, result.calls)
        said = result.text.strip()
        steps.audit.record("negotiation.judged", load_id=load.id, verdict=verdict.verdict,
                           expected=verdict.expected, got=verdict.got, said=said[:500])  # fmt: skip
        if verdict.right:
            return update
        name = load.refs.shipment_id or load.id
        quoted = f" It said: “{said[:300]}”" if said else ""
        if verdict.verdict == "missed":
            what = "did not do it"
        else:
            what = f"asked for {verdict.got} instead"
        text = (
            f"⚠️ Load {name}: the rules say {verdict.expected} ({expected.get('why')}); the "
            f"negotiation agent {what}.{quoted} The offers are looked at again with the next "
            f"offer, or now with /negotiate {name}."
        )
        await alert(load.id, f"judged:{verdict.verdict}:{verdict.expected}:{verdict.got}", text)
        return update

    async def vet(state: LoadState) -> LoadState:
        load = await vet_offers(ctx.providers, state["load_id"])
        return {"expected_step": next_step(load).as_dict(load.id)}

    async def after_negotiation(state: LoadState) -> str:
        load = await storage.get(state["load_id"])
        return "wait_dispatch" if load.status is LoadStatus.BOOKED else "wait_offers"

    def after_dispatch_wait(state: LoadState) -> str:
        event = state.get("last_event") or {}
        return "wait_dispatch" if event.get("kind") == "offer" else "dispatched"

    async def dispatched(state: LoadState) -> LoadState:
        await tender.mark_dispatched(ctx, state["load_id"])
        return {}

    def after_desk(state: LoadState) -> str:
        decision = state.get("tender_decision")
        if decision == "accepted":
            return "loadboard"
        return END if decision == "declined" else "wait_decision"

    async def after_post(state: LoadState) -> str:
        load = await storage.get(state["load_id"])
        return "wait_offers" if load.status in ON_THE_BOARDS else "wait_post"

    graph = StateGraph(LoadState)
    graph.add_node("price", price)
    graph.add_node("wait_decision", wait_for("decide_again", again="shipper_desk"))
    graph.add_node("wait_post", wait_for("post_again", again="loadboard"))
    graph.add_node("wait_offers", wait_for("offer", again="negotiation"))
    graph.add_node("vet", vet)
    # an offer while the signed rate con is awaited is only taken in (the load is booked)
    graph.add_node("wait_dispatch", wait_for("rate_con_signed", "dispatched", "offer"))
    graph.add_node("dispatched", dispatched)
    graph.add_edge(START, "price")
    graph.add_edge("price", "shipper_desk")
    steps.add(
        graph,
        AgentStep(tender.SHIPPER_DESK, tender.desk_task, finish_desk),
        after_desk,
        ["loadboard", "wait_decision", END],
    )
    graph.add_edge("wait_decision", "price")  # deciding later: the market moved
    steps.add(
        graph,
        AgentStep(tender.LOADBOARD, tender.post_task, finish_post),
        after_post,
        ["wait_offers", "wait_post"],
    )
    graph.add_edge("wait_post", "loadboard")
    graph.add_edge("wait_offers", "vet")
    graph.add_edge("vet", "negotiation")
    steps.add(
        graph,
        AgentStep(tender.NEGOTIATION, tender.negotiation_task, finish_negotiation),
        after_negotiation,
        ["wait_dispatch", "wait_offers"],
    )
    graph.add_conditional_edges("wait_dispatch", after_dispatch_wait,
                                ["wait_dispatch", "dispatched"])  # fmt: skip
    graph.add_edge("dispatched", END)
    return graph.compile(checkpointer=checkpointer, name="load_lifecycle")
