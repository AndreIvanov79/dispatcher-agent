"""A truck marked free: its own run, one thread per `/free` (`tenant:truck:<av_id>`).

    rank → [truck_dispatch agent] → card → wait: pick | refresh | booked | cancel
    pick ─→ bid_check ─(email, allowed)→ [bid_approve] → bid_send → wait
                      └─(stale button, sent already, no email, denied)→ wait (a notice says why)
    refresh → rank (a new card; the buttons of the old one are refused)
    cancel → close → END          booked → END

The shortlist and the bid are the code's (`truck_dispatch`): which loads, in what
order, for how much. With `truck_dispatch.mode: agent` the dispatch agent chooses the
loads and their order from the facts alone (`list_candidates`, `propose_shortlist`); the
rules judge its list (audit `truck_dispatch.judged`, a notice when it is not right), the
card leaves out what breaks a rule and the bids stay the code's. When the agent fails,
the card shows the rules' list.

The dispatcher picks one; the bid email waits for an approval like any external action
(`policies.actions.bid_load`: `auto` sends it on the pick, `deny_if` sees the computed
facts: rpm, all_in_rpm, deadhead_miles, market_pct, broker_check, rate_to_min_rpm). A
rate confirmation in answer books the truck.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from dispatch.availability import when_local
from dispatch.domain import Availability
from dispatch.domain.models import AvailabilityStatus, utcnow
from dispatch.flows.agent_steps import AgentResult, AgentStep, AgentSteps, merge_runs
from dispatch.flows.inbound import InboundServices
from dispatch.flows.lifecycle_graph import wait_for
from dispatch.flows.tender import AgentSpec, TenderContext
from dispatch.infra.audit import AuditSink
from dispatch.infra.idempotency import InDoubtError, Outbox
from dispatch.notify import bid_card, shortlist_buttons, shortlist_card
from dispatch.policies import Mode
from dispatch.ports.base import Capability, Port
from dispatch.ports.fleet import Fleet
from dispatch.ports.mail import OutgoingMail
from dispatch.tools.replies import bid_subject, bid_text
from dispatch.truck_dispatch import (
    Candidate,
    PicksJudgement,
    Shortlist,
    agent_shortlist,
    judge_picks,
    make_shortlist,
    proposed,
)

log = logging.getLogger(__name__)

BID_ACTION = "bid_load"
TRUCK_EVENTS = ("pick", "refresh", "booked", "cancel")
TRUCK_VALUES = ("availability_id", "dispatcher", "unit_number", "round", "bid_summary", "load_id")
TRUCK_DISPATCH = AgentSpec(
    "truck_dispatch",
    "truck_dispatch",
    ("list_candidates", "propose_shortlist"),
    max_model_calls=6,
    max_tool_calls=6,
)


def truck_dispatch_task(availability_id: str) -> str:
    return (
        f"Truck {availability_id} is free. Call list_candidates, choose the loads for the "
        "dispatcher's card and give them, best first, with propose_shortlist."
    )


class TruckState(TypedDict, total=False):
    availability_id: str
    dispatcher: str | None  # who marked it free: the truck's cards go to them
    unit_number: str | None
    round: int  # the shortlist's number: buttons of an older one are refused
    shortlist: dict[str, Any] | None  # Shortlist as JSON
    bid: dict[str, Any] | None  # the bid being made: what the approval and the send need
    bid_answer: dict[str, Any] | None  # the dispatcher's answer to its approval
    bid_summary: str | None
    load_id: str | None  # the load it was booked with
    closed: bool | None
    last_event: dict[str, Any] | None
    claude_runs: Annotated[dict[str, Any], merge_runs]  # the dispatch agent (anthropic)
    claude_decisions: Annotated[dict[str, Any], merge_runs]


def truck_thread_id(tenant_id: str, availability_id: str) -> str:
    return f"{tenant_id}:truck:{availability_id}"


def is_truck_thread(thread_id: str) -> bool:
    return ":truck:" in thread_id


def is_truck_subject(subject: str) -> bool:
    """Events and runs are keyed by what they are about: a load or a truck marked free."""
    return subject.startswith("av_")


@dataclass(frozen=True)
class _Run:
    """What the steps of a truck's run share."""

    ctx: TenderContext
    services: InboundServices
    outbox: Outbox
    audit: AuditSink

    @property
    def tenant(self) -> str:
        return self.ctx.config.tenant_id

    async def availability(self, availability_id: str) -> Availability | None:
        store = self.services.availabilities
        return await asyncio.to_thread(store.availability, self.tenant, availability_id)

    async def extra(self, availability_id: str) -> dict[str, Any]:
        store = self.services.availabilities
        return await asyncio.to_thread(store.availability_extra, self.tenant, availability_id)

    async def keep(self, availability_id: str, **values: Any) -> None:
        store = self.services.availabilities
        extra = {**await self.extra(availability_id), **values}
        await asyncio.to_thread(store.set_availability_extra, self.tenant, availability_id, extra)

    async def fleet(self) -> Fleet:
        source = self.ctx.providers.fleet
        return await source.fleet() if source else Fleet()

    async def tell(self, state: TruckState, key: str, text: str) -> None:
        """A notice to the truck's dispatcher, said once per key."""
        av = state["availability_id"]

        async def send() -> str:
            await self.services.notifier.notice(text, to=state.get("dispatcher"))
            return "sent"

        await self.outbox.once(self.outbox.key(av, key), "notice", send, load_id=av)

    def message_id(self, local: str) -> str:
        domain = (self.ctx.config.company.email or "").rpartition("@")[2] or "dispatch.invalid"
        return f"<{local}@{domain}>"


def _event(state: TruckState) -> tuple[str, dict[str, Any]]:
    event = state.get("last_event") or {}
    return event.get("kind") or "", dict(event.get("payload") or {})


def build_truck_run(
    ctx: TenderContext,
    services: InboundServices,
    outbox: Outbox,
    audit: AuditSink,
    checkpointer: BaseCheckpointSaver | None,
    steps: AgentSteps | None = None,
) -> Any:
    """`steps`: the agent steps of the flow; the dispatch agent runs when
    `truck_dispatch.mode` is `agent` (and needs them)."""
    run = _Run(ctx, services, outbox, audit)
    config = ctx.config
    settings = config.truck_dispatch
    agent = settings.mode == "agent"
    if agent and steps is None:
        raise ValueError("truck_dispatch.mode: agent needs the flow's agent steps")
    name = TRUCK_DISPATCH.name

    async def rank(state: TruckState) -> TruckState:
        av = await run.availability(state["availability_id"])
        if av is None or av.status != "open":
            return {"closed": True}
        fleet = await run.fleet()
        shortlist = await make_shortlist(ctx.providers, settings, fleet, av)
        round_ = (state.get("round") or 0) + 1
        dumped = shortlist.model_dump(mode="json")
        await run.keep(av.id, shortlist=dumped, round=round_)
        return {"shortlist": dumped, "round": round_, "bid": None, "bid_answer": None,
                "claude_runs": {name: None}, "claude_decisions": {name: {}}}  # fmt: skip

    def after_rank(state: TruckState) -> str:
        if state.get("closed"):
            return END
        return name if agent else "card"

    async def finish_dispatch(state: TruckState, result: AgentResult) -> TruckState:
        """The agent's list, judged by the rules' shortlist made before it ran: into
        the audit, to the dispatcher when it is not right. The card gets the agent's
        list without the loads the code would not bid on."""
        av_id, round_ = state["availability_id"], state.get("round") or 1
        rules = Shortlist.model_validate(state.get("shortlist") or {})
        picks = proposed(result.calls)
        verdict = judge_picks(rules, picks)
        said = result.text.strip()
        audit.record("truck_dispatch.judged", load_id=av_id, verdict=verdict.verdict,
                     expected=verdict.expected, got=verdict.got, why=verdict.why,
                     said=said[:500], unit=rules.unit_number)  # fmt: skip
        if not verdict.right:
            await run.tell(state, f"judged:{round_}", _judged_text(rules, verdict, said))
        final = agent_shortlist(rules, picks, settings.shortlist_size)
        dumped = final.model_dump(mode="json")
        await run.keep(av_id, shortlist=dumped)
        return {"shortlist": dumped}

    async def dispatch_failed(state: TruckState, exc: Exception) -> TruckState:
        """The agent failed (its model down, say): the card shows the rules' list, the
        dispatcher is told, and the audit has it as a verdict of its own."""
        av_id, round_ = state["availability_id"], state.get("round") or 1
        rules = Shortlist.model_validate(state.get("shortlist") or {})
        error = f"{type(exc).__name__}: {exc}"
        log.warning("dispatch agent for %s failed: %s", av_id, error)
        audit.record("truck_dispatch.judged", load_id=av_id, verdict="failed",
                     expected="a list", got=error[:500], why="", said="",
                     unit=rules.unit_number)  # fmt: skip
        await run.tell(state, f"failed:{round_}",
                       f"⚠️ Truck {rules.unit_number}: the dispatch agent failed "
                       f"({type(exc).__name__}); the card shows the rules' list.")  # fmt: skip
        note = "the dispatch agent failed: the rules' list"
        final = rules.model_copy(update={"notes": [*rules.notes, note]})
        dumped = final.model_dump(mode="json")
        await run.keep(av_id, shortlist=dumped)
        return {"shortlist": dumped}

    async def card(state: TruckState) -> TruckState:
        av_id, round_ = state["availability_id"], state.get("round") or 1
        av = await run.availability(av_id)
        shortlist = Shortlist.model_validate(state.get("shortlist") or {})
        fleet = await run.fleet()
        truck = fleet.truck(shortlist.truck_id)
        driver = fleet.driver_of(truck) if truck else None
        carrier = fleet.carrier_of(truck) if truck else None
        client = f"{carrier.name} (MC {carrier.mc_number})" if carrier else ""
        who = " · ".join(p for p in (driver.name if driver else "no driver", client) if p)
        text = shortlist_card(
            shortlist,
            truck=f"T{truck.label()[1:]}" if truck else f"Truck {shortlist.unit_number}",
            who=who,
            when=when_local(av, utcnow()) if av else "?",
        )
        buttons = shortlist_buttons(av_id, round_, len(shortlist.picks))

        async def send() -> str:
            return await services.notifier.card(text, buttons, to=state.get("dispatcher")) or ""

        await outbox.once(outbox.key(av_id, f"card:{round_}"), "shortlist_card", send,
                          load_id=av_id)  # fmt: skip
        return {}

    def after_wait(state: TruckState) -> str:
        kind, _ = _event(state)
        return {"pick": "bid_check", "refresh": "rank", "cancel": "close"}.get(kind, "booked")

    async def bid_check(state: TruckState) -> TruckState:
        """The pick: still the latest list, not bid on yet, an email to send to, and the
        policy allows it. Otherwise the dispatcher is told why and the run waits."""
        av_id = state["availability_id"]
        _, payload = _event(state)
        n, round_ = int(payload.get("n") or 0), int(payload.get("round") or 0)
        key = f"pick:{round_}:{n}:{payload.get('pressed') or ''}"
        if round_ != state.get("round"):
            await run.tell(state, key, "That list was replaced by a newer one: use the new card.")
            return {"bid": None}
        shortlist = Shortlist.model_validate(state.get("shortlist") or {})
        c = shortlist.pick(n)
        if c is None:
            await run.tell(state, key, f"There is no #{n} on the list.")
            return {"bid": None}
        m = c.match
        bids = (await run.extra(av_id)).get("bids") or []
        if any(b.get("match_id") == c.match_id for b in bids):
            await run.tell(state, key, f"A bid on #{n} ({m.lane()}) was sent already.")
            return {"bid": None}
        if not m.contact_email:
            phone = m.contact_phone or m.contact or "no phone posted"
            await run.tell(state, key,
                           f"📞 #{n} {m.lane()}: {m.broker_name or 'the broker'} posted no email; "
                           f"call {phone}. Booked by phone: /booked {shortlist.unit_number} "
                           f"#{n} <rate>.")  # fmt: skip
            return {"bid": None}
        fleet = await run.fleet()
        truck = fleet.truck(shortlist.truck_id)
        if truck is None:
            await run.tell(state, key, f"Truck {shortlist.unit_number} left the fleet.")
            return {"bid": None}
        subject = bid_subject(m)
        text = bid_text(m, truck, fleet.carrier_of(truck), empty_in=shortlist.place, amount=c.bid)
        args = {"availability_id": av_id, "match_id": c.match_id, "amount": float(c.bid)}
        facts = _facts(c, truck.min_rpm if truck.min_rpm is not None else settings.min_rpm)
        decision = config.policies.decide(BID_ACTION, {**args, **facts}, external=True)
        audit.record("policy.decision", tool=BID_ACTION, mode=decision.mode.value,
                     reason=decision.reason, args=args, load_id=av_id)  # fmt: skip
        if decision.mode is Mode.DENY:
            await run.tell(state, key, f"⛔ Bid #{n} ({m.lane()}) not sent: company policy "
                                       f"({decision.reason}).")  # fmt: skip
            return {"bid": None}
        company = config.company
        body = f"{text}\n\n{company.name}\n{company.contact}"
        return {
            "bid": {
                "args": args,
                "mode": decision.mode.value,
                "reason": decision.reason,
                "n": n,
                "to": m.contact_email,
                "subject": subject,
                "body": body,
                "by": payload.get("by"),
                "card": bid_card(
                    n, c, unit=shortlist.unit_number, to=m.contact_email, subject=subject, text=body
                ),
            },
            "bid_answer": None,
        }

    def after_bid_check(state: TruckState) -> str:
        bid = state.get("bid")
        if not bid:
            return "wait"
        return "bid_send" if bid["mode"] == Mode.AUTO.value else "bid_approve"

    async def bid_approve(state: TruckState) -> TruckState:
        bid = state.get("bid") or {}
        answer = interrupt(
            {
                "name": BID_ACTION,
                "args": bid["args"],
                "description": f"Approval needed: {BID_ACTION}. Policy: {bid['reason']}.",
                "allowed_decisions": ["approve", "reject"],
                "runtime": "code",
                "card": bid["card"],
            }
        )
        return {"bid_answer": dict(answer or {})}

    async def bid_send(state: TruckState) -> TruckState:
        av_id = state["availability_id"]
        bid = state.get("bid") or {}
        answer = state.get("bid_answer")
        n, args = bid["n"], bid["args"]
        shortlist = Shortlist.model_validate(state.get("shortlist") or {})
        c = shortlist.candidate(args["match_id"])
        done: TruckState = {"bid": None, "bid_answer": None}
        if c is None:
            return done
        key = f"bid:{c.match_id}"
        if answer is not None and answer.get("type") != "approve":
            why = answer.get("message") or "rejected"
            await run.tell(state, f"{key}:rejected", f"✖ Bid #{n} not sent ({why}).")
            return done
        av = await run.availability(av_id)
        if av is None or av.status != "open":
            await run.tell(state, f"{key}:closed",
                           f"✖ Bid #{n} not sent: truck {shortlist.unit_number} is no longer "
                           "free.")  # fmt: skip
            return done
        mail_send = ctx.providers.first(Port.MAIL, Capability.MAIL_SEND)
        message_id = run.message_id(f"bid.{av_id}.{c.match.external_id}")
        mail = OutgoingMail(to=[bid["to"]], subject=bid["subject"], body_text=bid["body"],
                            message_id=message_id)  # fmt: skip
        links = services.mail_links
        purpose = f"bid:{c.match_id}"
        await asyncio.to_thread(links.link_mail, run.tenant, message_id, av_id, purpose)

        async def send() -> str:
            used: str = await mail_send.send(mail)
            if used and used != message_id:
                await asyncio.to_thread(links.link_mail, run.tenant, used, av_id, purpose)
            return used or message_id

        try:
            sent = await outbox.once(outbox.key(av_id, key), BID_ACTION, send, load_id=av_id)
        except InDoubtError:
            return {**done, "bid_summary": f"bid #{n} in doubt"}  # announced by the worker
        audit.record("tool.executed", tool=BID_ACTION, key=outbox.key(av_id, key),
                     status="success", args=args, load_id=av_id)  # fmt: skip
        m = c.match
        entry = {"match_id": c.match_id, "n": n, "amount": str(c.bid), "to": bid["to"],
                 "message_ids": sorted({message_id, sent}), "broker_mc": m.broker_mc,
                 "broker_name": m.broker_name, "origin": m.origin,
                 "destination": m.destination, "pickup_date": m.pickup_date.isoformat(),
                 "sent_at": utcnow().isoformat(), "by": bid.get("by")}  # fmt: skip
        bids = (await run.extra(av_id)).get("bids") or []
        if not any(b.get("match_id") == c.match_id for b in bids):
            await run.keep(av_id, bids=[*bids, entry])
        summary = f"bid #{n}: ${c.bid:,.0f} to {bid['to']} for {m.lane()}"
        await run.tell(state, f"{key}:sent",
                       f"✉️ Bid #{n} sent: ${c.bid:,.0f} to {bid['to']} for {m.lane()} "
                       f"(pickup {m.pickup_date:%m/%d}). Their rate confirmation books truck "
                       f"{shortlist.unit_number}.")  # fmt: skip
        return {**done, "bid_summary": summary}

    async def close(state: TruckState) -> TruckState:
        av_id = state["availability_id"]
        _, payload = _event(state)
        status: AvailabilityStatus = "expired" if payload.get("expired") else "cancelled"
        store = services.availabilities
        closed = await asyncio.to_thread(store.close_availability, run.tenant, av_id, status)
        if closed is not None and not payload.get("quiet"):
            why = (f"the mark expired after {settings.free_for_hours} h" if status == "expired"
                   else f"by {payload.get('by') or 'a dispatcher'}")  # fmt: skip
            await run.tell(state, "closed",
                           f"⚪ Truck {closed.unit_number} is no longer free in {closed.place} "
                           f"({why}).")  # fmt: skip
        return {"closed": True}

    async def booked(state: TruckState) -> TruckState:
        _, payload = _event(state)
        return {"closed": True, "load_id": payload.get("load_id")}

    graph = StateGraph(TruckState)
    graph.add_node("rank", rank)
    if agent and steps is not None:
        step = AgentStep(TRUCK_DISPATCH, truck_dispatch_task, finish_dispatch,
                         subject="availability_id", fallback=dispatch_failed)  # fmt: skip
        steps.add(graph, step, lambda state: "card", ["card"])
    graph.add_node("card", card)
    graph.add_node("wait", wait_for(*TRUCK_EVENTS, subject="availability_id"))
    graph.add_node("bid_check", bid_check)
    graph.add_node("bid_approve", bid_approve)
    graph.add_node("bid_send", bid_send)
    graph.add_node("close", close)
    graph.add_node("booked", booked)
    graph.add_edge(START, "rank")
    graph.add_conditional_edges("rank", after_rank, [name if agent else "card", END])
    graph.add_edge("card", "wait")
    graph.add_conditional_edges("wait", after_wait, ["bid_check", "rank", "close", "booked"])
    graph.add_conditional_edges("bid_check", after_bid_check, ["wait", "bid_approve", "bid_send"])
    graph.add_edge("bid_approve", "bid_send")
    graph.add_edge("bid_send", "wait")
    graph.add_edge("close", END)
    graph.add_edge("booked", END)
    return graph.compile(checkpointer=checkpointer, name="truck_run")


def _judged_text(rules: Shortlist, verdict: PicksJudgement, said: str) -> str:
    what = {
        "missed": "proposed no load",
        "unknown": f"picked loads that are not on the boards ({verdict.why})",
        "excluded": f"picked loads that break a rule ({verdict.why})",
        "not_top": f"put first a load further down ({verdict.why})",
    }.get(verdict.verdict, verdict.verdict)
    quoted = f" It said: “{said[:300]}”" if said else ""
    return (
        f"⚠️ Truck {rules.unit_number}: the dispatch agent {what}; the rules: "
        f"{verdict.expected}.{quoted} The card leaves out loads that break a rule; "
        "🔄 Refresh asks again."
    )


def _facts(c: Candidate, min_rpm: float) -> dict[str, Any]:
    """What a bid policy's `deny_if` may test: computed by code, never by a model."""
    return {
        "amount": float(c.bid),
        "rpm": c.rpm,
        "all_in_rpm": c.all_in_rpm,
        "deadhead_miles": c.deadhead_miles,
        "loaded_miles": c.loaded_miles,
        "market_pct": c.market_pct,
        "broker_check": c.broker_check,
        "rate_to_min_rpm": round(c.rpm / min_rpm, 3) if min_rpm else None,
    }
