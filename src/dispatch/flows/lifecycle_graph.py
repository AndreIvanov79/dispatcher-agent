"""A load's own run, brokered side: one thread per load (`tenant:load:<id>`).

    price → shipper_desk ─(accepted)→ loadboard ─(posted)→ wait: offer ⟲
                         ├─(declined)→ END    └─(not posted)→ wait: post_again → loadboard
                         └─(no decision)→ wait: decide_again → price (afresh)

It starts when an email brings a brokered tender (the inbound graph hands over) and
can last days. A `wait` step pauses on `interrupt()` until the worker delivers an
event the step names: an offer, a reply, a dispatcher's "decide again". Nobody is
asked to approve a wait. Approvals inside agent steps pause the run as before.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from dispatch.domain.status import ON_THE_BOARDS
from dispatch.flows import tender
from dispatch.flows.agent_steps import AgentStep, AgentSteps, merge_runs

LOAD_VALUES = ("load_id", "tender_decision", "desk_summary", "posting_summary", "last_event")
EVENT = "event"  # interrupt type of a wait


class LoadState(TypedDict, total=False):
    load_id: str
    tender_decision: str | None
    desk_summary: str | None
    posting_summary: str | None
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


def build_lifecycle(
    ctx: tender.TenderContext, steps: AgentSteps, checkpointer: BaseCheckpointSaver | None
) -> Any:
    storage = ctx.providers.storage

    async def price(state: LoadState) -> LoadState:
        await tender.price(ctx, state["load_id"])
        return {}

    async def finish_desk(state: LoadState, text: str) -> LoadState:
        decision = await tender.tender_decision(ctx, state["load_id"])
        return {"tender_decision": decision, "desk_summary": text}

    async def finish_post(state: LoadState, text: str) -> LoadState:
        return {"posting_summary": text}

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
    graph.add_node("wait_offers", wait_for("offer"))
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
    graph.add_edge("wait_offers", "wait_offers")  # offers are handled in a later step
    return graph.compile(checkpointer=checkpointer, name="load_lifecycle")
