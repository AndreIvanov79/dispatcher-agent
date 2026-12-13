"""A load's own run: one thread per load (`tenant:load:<id>`).

Brokered (a shipper's tender):

    price → shipper_desk ─(accepted)→ loadboard ─(posted)→ wait: offer → vet → negotiation
                         ├─(declined)→ END    └─(not posted)→ wait: post_again → loadboard
                         └─(no decision)→ wait: decide_again → price (afresh)

    negotiation ─(booked)→ wait: rate_con_signed | dispatched → dispatched → END
                └─(not yet: countered, or waiting for better)→ wait: offer (afresh)

Carrier (a broker's rate confirmation for one of our trucks, or `/booked`):

    (truck matched?) ─(no)→ ask_truck → wait: truck ─(chosen)→ carrier_booked
                     │                              └─(not ours)→ END (cancelled)
                     └─(yes)→ carrier_booked → wait: dispatched | rate_con → dispatched → END

It starts when an email brings a brokered tender or a rate confirmation for our trucks
(the inbound graph hands over), and can last days. A `wait` step pauses on
`interrupt()` until the worker delivers an event the step names: an offer, a reply, a
dispatcher's "decide again". Nobody is asked to approve a wait. Approvals inside agent
steps pause the run as before.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from dispatch.domain import Direction, LoadStatus, transition
from dispatch.domain.status import ON_THE_BOARDS
from dispatch.flows import ratecon, tender
from dispatch.flows.agent_steps import AgentResult, AgentStep, AgentSteps, merge_runs
from dispatch.flows.inbound import InboundServices
from dispatch.infra.idempotency import Outbox
from dispatch.negotiation import judge, next_step
from dispatch.notify import truck_question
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


def wait_for(*kinds: str, again: str | None = None, subject: str = "load_id") -> Any:
    """A step that waits for one of `kinds`. `again`: an agent that runs afresh
    after the wait (its earlier conversation is dropped). `subject`: the state key of
    what the run is about (a load, a truck marked free)."""

    async def wait(state: Any) -> Any:
        event = interrupt({"type": EVENT, "waiting_for": list(kinds), "load_id": state[subject]})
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
    *,
    services: InboundServices | None = None,
    outbox: Outbox | None = None,
) -> Any:
    storage = ctx.providers.storage
    services = services or InboundServices()
    outbox = outbox or Outbox(steps.idempotency, steps.audit, ctx.config.tenant_id)

    async def route(state: LoadState) -> str:
        load = await storage.get(state["load_id"])
        if load.direction is Direction.BROKERED:
            return "price"
        return "carrier_booked" if load.truck is not None else "ask_truck"

    async def ask_truck(state: LoadState) -> LoadState:
        """A rate confirmation no truck of ours was matched to: the load's dispatcher
        says which (free trucks first), or that it is not ours."""
        load = await storage.get(state["load_id"])
        fleet = await ratecon.fleet_of(ctx)
        tenant = ctx.config.tenant_id
        free = {a.truck_id: a for a in await asyncio.to_thread(
            services.availabilities.open_availabilities, tenant)}  # fmt: skip
        trucks = sorted(fleet.trucks, key=lambda t: (t.id not in free, t.unit_number))
        choices = [(f"🚛 {t.unit_number}" + (f" · {free[t.id].place}" if t.id in free else ""),
                    t.id) for t in trucks]  # fmt: skip
        text, buttons = truck_question(load, choices)

        async def send() -> str:
            return await services.notifier.card(text, buttons, to=load.assigned_dispatcher) or ""

        await outbox.once(outbox.key(load.id, "ask_truck"), "truck_card", send, load_id=load.id)
        return {}

    async def choose_truck(state: LoadState) -> LoadState:
        load = await storage.get(state["load_id"])
        if load.truck is not None or load.status is not LoadStatus.PARSED:
            return {}  # booked (or closed) meanwhile
        payload = (state.get("last_event") or {}).get("payload") or {}
        by = payload.get("by") or "a dispatcher"
        name = load.refs.shipment_id or load.id
        if not payload.get("truck_id"):
            closed = transition(load, LoadStatus.CANCELLED).model_copy(
                update={"notes": f"Not for our trucks (said {by})."}
            )
            await storage.upsert(closed, expected_version=load.version)
            return {}
        fleet = await ratecon.fleet_of(ctx)
        truck = fleet.truck(payload["truck_id"])
        if truck is None:
            text = f"Rate confirmation {name}: that truck left the fleet; pick another."
            await alert(load.id, f"gone:{payload['truck_id']}", text)
            return {}
        tenant = ctx.config.tenant_id
        item = next((a for a in await asyncio.to_thread(
            services.availabilities.open_availabilities, tenant) if a.truck_id == truck.id),
            None)  # fmt: skip
        found = ratecon.TruckFound(truck, f"chosen by {by}", item)
        await ratecon.book_truck(ctx, services, steps.audit, fleet, load.id, found)
        return {}

    async def after_choose(state: LoadState) -> str:
        load = await storage.get(state["load_id"])
        if load.status is LoadStatus.CANCELLED:
            return END
        return "carrier_booked" if load.truck is not None else "wait_truck"

    async def carrier_booked(state: LoadState) -> LoadState:
        return {}

    def after_carrier_wait(state: LoadState) -> str:
        event = state.get("last_event") or {}
        return "wait_carrier" if event.get("kind") == "rate_con" else "dispatched"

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
    graph.add_node("ask_truck", ask_truck)
    graph.add_node("wait_truck", wait_for("truck"))
    graph.add_node("choose_truck", choose_truck)
    graph.add_node("carrier_booked", carrier_booked)
    # a load booked by phone hears when its rate confirmation came (step 7 waits for it)
    graph.add_node("wait_carrier", wait_for("dispatched", "rate_con"))
    graph.add_conditional_edges(START, route, ["price", "ask_truck", "carrier_booked"])
    graph.add_edge("ask_truck", "wait_truck")
    graph.add_edge("wait_truck", "choose_truck")
    graph.add_conditional_edges("choose_truck", after_choose,
                                ["carrier_booked", "wait_truck", END])  # fmt: skip
    graph.add_edge("carrier_booked", "wait_carrier")
    graph.add_conditional_edges("wait_carrier", after_carrier_wait,
                                ["wait_carrier", "dispatched"])  # fmt: skip
    graph.add_node("price", price)
    graph.add_node("wait_decision", wait_for("decide_again", again="shipper_desk"))
    graph.add_node("wait_post", wait_for("post_again", again="loadboard"))
    graph.add_node("wait_offers", wait_for("offer", again="negotiation"))
    graph.add_node("vet", vet)
    # an offer while the signed rate con is awaited is only taken in (the load is booked)
    graph.add_node("wait_dispatch", wait_for("rate_con_signed", "dispatched", "offer"))
    graph.add_node("dispatched", dispatched)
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
