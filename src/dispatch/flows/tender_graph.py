"""The inbound graph on LangGraph (one thread per email), and the facade over it and
the per-load graph (`lifecycle_graph.py`).

    intake ─(carries a load)→ extract → assign → documents → notify
           │                    → (brokered tender?) → handoff → END
           │                       ⇒ the load's own run starts on `tenant:load:<id>`
           │            ⇒ (a broker's rate confirmation for our trucks: `truck` books one
           │               first, see `ratecon.py`; its load's run asks when none matched)
           ├─(answers our bid)→ rate con: extract …  other: bid_reply → END
           ├─(carrier)→ offer ─(kept on a load)→ END  ⇒ an `offer` event for its run
           │                  └─(no load, no price)→ notice → END
           ├─(update)→ notice → END
           └─(other)→ END

An answer to mail we sent about a load skips the intake model: it goes to `offer`.

LangGraph owns the flow: state, checkpoints, and the pause while a dispatcher
decides. Agent steps run on the runtime the tenant picked (`agent_steps.py`).

An email's thread hands over to its load's thread: `start`/`process` return the
load run's outcome (with the email's values), and `resume`/`status` on the email's
thread reach the load's run, so a caller can keep using the thread it started.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, TypedDict

from anthropic import AsyncAnthropic
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from dispatch import offers
from dispatch.config import AgentRuntime, TenantConfig
from dispatch.domain import Availability, Load, LoadStatus
from dispatch.extraction import ExtractedLoad
from dispatch.flows import inbound, ratecon, tender
from dispatch.flows.agent_steps import AgentSteps, ModelFactory
from dispatch.flows.base import ApprovalRequest, Decision, RunOutcome
from dispatch.flows.inbound import InboundServices
from dispatch.flows.lifecycle_graph import (
    LOAD_VALUES,
    build_lifecycle,
    is_load_thread,
    is_wait,
    load_thread_id,
)
from dispatch.flows.structured import structured_call
from dispatch.flows.truck_graph import (
    TRUCK_DISPATCH,
    TRUCK_VALUES,
    build_truck_run,
    is_truck_subject,
    is_truck_thread,
    truck_thread_id,
)
from dispatch.infra.audit import AuditSink, MemoryAuditLog
from dispatch.infra.checkpointer import open_checkpointer
from dispatch.infra.idempotency import IdempotencyStore, MemoryIdempotencyStore, Outbox
from dispatch.infra.mail_links import MailLink
from dispatch.intake import LOAD_CATEGORIES, LlmTriager, MailCategory, Triage
from dispatch.ports.mail import MailMessage
from dispatch.registry import Providers, build_providers
from dispatch.runtime_anthropic.client import (
    ClaudeRefusalError,
    ClaudeTruncatedError,
    make_client,
)
from dispatch.runtime_langchain.extraction import StructuredOutputError
from dispatch.runtime_langchain.middleware import approval_description
from dispatch.runtime_langchain.models import build_chat_model
from dispatch.tools import Tool, build_tools
from dispatch.truck_dispatch import Candidate

__all__ = ["ModelFactory", "TenderFlow", "open_flow"]

TENDER_AGENTS = (
    "intake",
    "extraction",
    "offer_intake",
    "shipper_desk",
    "loadboard",
    "negotiation",
)
VALUES = (
    "category",
    "intake_source",
    "assigned_dispatcher",
    "load_id",
    "document_type",
    "extraction_source",
    "repeat_changes",
    "repeat_updated",
    "load_thread",
    "offer_id",
    "offer_source",
    "offer_note",
    "answers",
    "rate_con_signed",
    "bid_for",
    "truck",
    "truck_how",
)
# Errors that end a run as "failed" instead of crashing the caller.
RUN_FAILURES = (
    ClaudeRefusalError,
    ClaudeTruncatedError,
    ModelRefusalError,
    StructuredOutputError,
)


class TenderState(TypedDict, total=False):
    email: dict[str, Any]
    category: str | None
    intake_source: str | None
    triage_reason: str | None
    assigned_dispatcher: str | None
    load_id: str | None
    document_type: str | None
    extraction_source: str | None
    repeat_changes: list[str] | None  # set when the shipment was already stored
    repeat_updated: bool | None
    load_thread: str | None  # the load's own run took over
    offer_id: str | None  # a carrier's offer kept on the load
    offer_source: str | None  # how it was read: template | llm
    offer_note: str | None  # why a carrier's email left no offer
    answers: str | None  # the purpose of our mail it answers (mail_links)
    rate_con_signed: bool | None  # the booked carrier sent the rate confirmation back
    bid_for: str | None  # an answer to our bid: the truck marked free it was for (av_ id)
    truck: str | None  # a rate confirmation for our trucks: the unit it booked
    truck_how: str | None  # how that truck was found


def _run_config(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


def _error(snapshot: Any) -> str | None:
    return next((str(t.error) for t in snapshot.tasks if getattr(t, "error", None)), None)


def _stopped(snapshot: Any) -> bool:
    """Stopped by an error (not paused): a step failed, or nothing is pending. An agent
    step that failed after an approval may still list that approval as pending."""
    return bool(snapshot.next) and (_error(snapshot) is not None or not snapshot.interrupts)


@dataclass(frozen=True)
class _Target:
    """Where a thread's run lives: the graph, its thread, and the email's values when
    an email's thread was handed over to its load."""

    graph: Any
    thread_id: str
    keys: tuple[str, ...]
    carried: Mapping[str, Any]


class TenderFlow:
    def __init__(
        self,
        config: TenantConfig,
        providers: Providers,
        checkpointer: BaseCheckpointSaver | None,
        *,
        runtime: AgentRuntime | None = None,
        model_factory: ModelFactory | None = None,
        anthropic_client: AsyncAnthropic | None = None,
        audit: AuditSink | None = None,
        idempotency: IdempotencyStore | None = None,
        prefer_llm: bool = False,
        services: InboundServices | None = None,
    ) -> None:
        self.config = config
        self.services = services or InboundServices()
        self.providers = providers
        # agents on a model; `negotiation.mode: rules` runs that step without one,
        # `truck_dispatch.mode: rules` has no such step
        rules = config.negotiation.mode == "rules"
        trucks = (TRUCK_DISPATCH.name,) if config.truck_dispatch.mode == "agent" else ()
        self.runtimes: dict[str, AgentRuntime] = {
            agent: runtime or config.runtime_for(agent)
            for agent in (*TENDER_AGENTS, *trucks)
            if not (rules and agent == "negotiation")
        }
        self.audit = audit or MemoryAuditLog()
        self.idempotency = idempotency or MemoryIdempotencyStore()
        self.outbox = Outbox(self.idempotency, self.audit, config.tenant_id)
        self.ctx = tender.TenderContext(config, providers, prefer_llm)
        specs = (tender.SHIPPER_DESK, tender.LOADBOARD, tender.NEGOTIATION, TRUCK_DISPATCH)
        names = dict.fromkeys(n for s in specs for n in s.tools)
        built = build_tools(
            providers,
            config,
            names,
            outbox=self.outbox,
            document_store=self.services.document_store,
            renderer=inbound.renderer_for(self.ctx, self.services),
            mail_links=self.services.mail_links,
            availabilities=self.services.availabilities,
        )
        self.tools: dict[str, Tool] = {t.name: t for t in built}
        self._model_factory = model_factory or (
            lambda agent: build_chat_model(config.langchain.model_for(agent))
        )
        self._client = anthropic_client
        models = self._model_factory

        def step_models(agent: str) -> BaseChatModel:
            if rules and agent == "negotiation":
                from dispatch.runtime_langchain.scripted import rules_model

                return rules_model()
            return models(agent)

        self.steps = AgentSteps(
            config=config,
            runtimes={**self.runtimes, **({"negotiation": "langchain"} if rules else {})},
            tools=self.tools,
            model_factory=step_models,
            claude_client=self._claude_client,
            audit=self.audit,
            idempotency=self.idempotency,
        )
        self.graph = self._build_graph(checkpointer)
        self.lifecycle = build_lifecycle(self.ctx, self.steps, checkpointer, self._alert,
                                         services=self.services, outbox=self.outbox)  # fmt: skip
        self.trucks = build_truck_run(self.ctx, self.services, self.outbox, self.audit,
                                      checkpointer, self.steps)  # fmt: skip

    async def _alert(self, load_id: str, key: str, text: str) -> None:
        """A notice to the load's dispatcher, said once per key."""
        load = await self.providers.storage.get(load_id)

        async def send() -> str:
            await self.services.notifier.notice(text, load)
            return "sent"

        await self.outbox.once(self.outbox.key(load_id, key), "alert", send, load_id=load_id)

    # --- runtime plumbing ----------------------------------------------------------

    def _claude_client(self) -> AsyncAnthropic:
        if self._client is None:
            self._client = make_client(self.config.anthropic)
        return self._client

    def _triager(self) -> LlmTriager:
        return structured_call(
            "intake",
            Triage,
            config=self.config,
            runtime=self.runtimes["intake"],
            model_factory=self._model_factory,
            claude_client=self._claude_client,
        )

    def _offer_reader(self) -> offers.OfferReader:
        return structured_call(
            "offer_intake",
            offers.OfferReading,
            config=self.config,
            runtime=self.runtimes["offer_intake"],
            model_factory=self._model_factory,
            claude_client=self._claude_client,
        )

    def _extractor(self) -> tender.LlmExtractor:
        return structured_call(
            "extraction",
            ExtractedLoad,
            config=self.config,
            runtime=self.runtimes["extraction"],
            model_factory=self._model_factory,
            claude_client=self._claude_client,
        )

    # --- graph ---------------------------------------------------------------------

    def _build_graph(self, checkpointer: BaseCheckpointSaver | None) -> Any:
        ctx = self.ctx
        services = self.services
        llm_triage = self._triager()
        llm_extract = self._extractor()
        read_offer = self._offer_reader()

        def email_of(state: TenderState) -> MailMessage:
            return MailMessage.model_validate(state["email"])

        async def intake(state: TenderState) -> TenderState:
            msg = email_of(state)
            link = await inbound.mail_link(ctx, services, msg)
            if link and is_truck_subject(link.load_id):  # a broker answers our bid
                values = await inbound.classify(msg, llm_triage, ctx.ocr_source)
                return TenderState(**values, bid_for=link.load_id, answers=link.purpose)  # type: ignore[typeddict-item]
            if link:
                return {"category": MailCategory.CARRIER_MESSAGE.value, "intake_source": "thread",
                        "triage_reason": "an answer to our mail about the load",
                        "load_id": link.load_id, "answers": link.purpose}  # fmt: skip
            values = await inbound.classify(msg, llm_triage, ctx.ocr_source)
            return TenderState(**values)  # type: ignore[typeddict-item]

        def after_intake(state: TenderState) -> str:
            category = MailCategory(state.get("category") or "other")
            if state.get("bid_for"):
                return "extract" if category is MailCategory.RATE_CONFIRMATION else "bid_reply"
            if category in LOAD_CATEGORIES:
                return "extract"
            if category is MailCategory.CARRIER_MESSAGE:
                return "offer"
            return "notice" if category in inbound.NOTICE_CATEGORIES else END

        async def offer(state: TenderState) -> TenderState:
            answers = state.get("answers")
            link = MailLink(state.get("load_id") or "", answers) if answers else None
            values = await inbound.take_offer(
                ctx, services, self.idempotency, email_of(state), read_offer, link
            )
            return TenderState(**values)  # type: ignore[typeddict-item]

        def after_offer(state: TenderState) -> str:
            return "notice" if state.get("offer_note") else END

        async def notice(state: TenderState) -> TenderState:
            category = state.get("category") or ""
            reason = "\n".join(
                r for r in (state.get("triage_reason"), state.get("offer_note")) if r
            )
            await inbound.notice(ctx, services, self.idempotency, email_of(state), category,
                                 reason, state.get("load_id"))  # fmt: skip
            return {}

        async def extract(state: TenderState) -> TenderState:
            values = await tender.extract(ctx, email_of(state), llm_extract)
            return TenderState(**values)  # type: ignore[typeddict-item]

        async def bid_reply(state: TenderState) -> TenderState:
            await ratecon.bid_reply(ctx, services, self.idempotency, email_of(state),
                                    state.get("bid_for") or "", state.get("answers") or "",
                                    state.get("triage_reason"))  # fmt: skip
            return {}

        async def after_extract_step(state: TenderState) -> str:
            if state.get("repeat_changes") is not None:
                return "repeat"
            load = await ctx.providers.storage.get(state["load_id"] or "")
            fleet = await ratecon.fleet_of(ctx)
            ours = ratecon.for_trucks(load, state.get("document_type"), fleet)
            return "truck" if ours else "assign"

        async def truck(state: TenderState) -> TenderState:
            values = await ratecon.take(ctx, services, self.audit, await ratecon.fleet_of(ctx),
                                        email_of(state), state["load_id"] or "",
                                        state.get("bid_for"))  # fmt: skip
            return TenderState(**values)  # type: ignore[typeddict-item]

        async def repeat(state: TenderState) -> TenderState:
            await inbound.repeat(
                ctx,
                services,
                self.idempotency,
                email_of(state),
                state["load_id"] or "",
                state.get("repeat_changes") or [],
                updated=bool(state.get("repeat_updated")),
            )
            return {}

        async def assign(state: TenderState) -> TenderState:
            values = await inbound.assign(ctx, services, state["load_id"] or "")
            return TenderState(**values)  # type: ignore[typeddict-item]

        async def documents(state: TenderState) -> TenderState:
            kind = state.get("document_type")
            await inbound.store_documents(ctx, services, email_of(state), state["load_id"] or "",
                                          pdf_kind=kind if kind == "rate_confirmation"
                                          else "tender")  # fmt: skip
            return {}

        async def notify(state: TenderState) -> TenderState:
            load_id, category = state["load_id"] or "", state.get("category") or ""
            await inbound.notify_new_load(ctx, services, self.idempotency, load_id, category)
            return {}

        async def after_notify(state: TenderState) -> str:
            load_id = state["load_id"] or ""
            if await tender.is_open_tender(ctx, load_id):
                return "handoff"
            load = await ctx.providers.storage.get(load_id)
            fleet = await ratecon.fleet_of(ctx)
            open_ = load.status in (LoadStatus.PARSED, LoadStatus.BOOKED)
            if open_ and ratecon.for_trucks(load, state.get("document_type"), fleet):
                return "handoff"  # a rate confirmation for our trucks: its run books or asks
            return END

        async def handoff(state: TenderState) -> TenderState:
            return {"load_thread": load_thread_id(self.config.tenant_id, state["load_id"] or "")}

        graph = StateGraph(TenderState)
        for name, node in (("intake", intake), ("notice", notice), ("extract", extract),
                           ("assign", assign), ("documents", documents), ("notify", notify),
                           ("handoff", handoff), ("repeat", repeat),
                           ("offer", offer), ("bid_reply", bid_reply),
                           ("truck", truck)):  # fmt: skip
            graph.add_node(name, node)
        graph.add_edge(START, "intake")
        graph.add_conditional_edges("intake", after_intake,
                                    ["extract", "offer", "notice", "bid_reply", END])  # fmt: skip
        graph.add_edge("bid_reply", END)
        graph.add_conditional_edges("offer", after_offer, ["notice", END])
        graph.add_edge("notice", END)
        graph.add_conditional_edges("extract", after_extract_step, ["assign", "repeat", "truck"])
        graph.add_edge("truck", "assign")
        graph.add_edge("repeat", END)
        graph.add_edge("assign", "documents")
        graph.add_edge("documents", "notify")
        graph.add_conditional_edges("notify", after_notify, ["handoff", END])
        graph.add_edge("handoff", END)
        return graph.compile(checkpointer=checkpointer, name="inbound")

    # --- API for UIs ---------------------------------------------------------------

    async def start(self, thread_id: str, email: MailMessage) -> RunOutcome:
        # A new run on an existing thread starts clean.
        reset: dict[str, Any] = dict.fromkeys(VALUES)
        reset["email"] = email.model_dump(mode="json")
        return await self._hand_over(await self._invoke(self._inbound(thread_id), reset))

    async def process(self, thread_id: str, email: MailMessage) -> RunOutcome:
        """Run an email at most once per thread: a paused or finished thread is reported
        as it is, a run that crashed continues from the step that failed. An email that
        brought a tender makes sure its load's run started."""
        target = self._inbound(thread_id)
        snapshot = await self.graph.aget_state(_run_config(thread_id))
        if not snapshot.values:
            return await self.start(thread_id, email)
        if _stopped(snapshot):  # retry the step that failed
            return await self._hand_over(await self._invoke(target, None))
        outcome = self._outcome(target, snapshot.values, list(snapshot.interrupts))
        return await self._hand_over(outcome)

    async def start_load(self, load_id: str) -> RunOutcome:
        """Start a load's run, at most once: an existing run is reported (or continued
        from the step that failed)."""
        target = self._load(load_id)
        snapshot = await self.lifecycle.aget_state(_run_config(target.thread_id))
        if not snapshot.values:
            return await self._invoke(target, {"load_id": load_id})
        if _stopped(snapshot):
            return await self._invoke(target, None)
        return self._outcome(target, snapshot.values, list(snapshot.interrupts))

    async def start_truck(
        self, availability_id: str, *, dispatcher: str | None, unit_number: str
    ) -> RunOutcome:
        """Start the run of a truck marked free, at most once (like `start_load`)."""
        target = self._subject(availability_id)
        snapshot = await self.trucks.aget_state(_run_config(target.thread_id))
        if not snapshot.values:
            start = {"availability_id": availability_id, "dispatcher": dispatcher,
                     "unit_number": unit_number}  # fmt: skip
            return await self._invoke(target, start)
        if _stopped(snapshot):
            return await self._invoke(target, None)
        return self._outcome(target, snapshot.values, list(snapshot.interrupts))

    async def book_by_phone(
        self, item: Availability, pick: Candidate, rate: Decimal, *, by: str
    ) -> Load:
        """A pick of a truck's list booked by phone: a load from the board's posting,
        booked for the truck (its rate confirmation completes it later)."""
        load = ratecon.phone_load(self.config.tenant_id, pick.match, rate, dispatcher=item.set_by)
        stored = await self.providers.storage.upsert(load)
        fleet = await ratecon.fleet_of(self.ctx)
        truck = fleet.truck(item.truck_id)
        if truck is None:
            raise ValueError(f"truck {item.unit_number} is not in the fleet")
        found = ratecon.TruckFound(truck, f"booked by phone ({by})", item)
        return await ratecon.book_truck(
            self.ctx, self.services, self.audit, fleet, stored.id, found
        )

    def thread_for(self, subject: str) -> str:
        """The thread of the run an event about `subject` goes to: a load's or a truck's."""
        return self._subject(subject).thread_id

    async def deliver(
        self, load_id: str, kind: str, payload: Mapping[str, Any] | None = None
    ) -> RunOutcome | None:
        """Hand an event to the run of a load (or of a truck marked free: `av_` ids).
        None when the run is not waiting for this kind (yet, or any more): the caller
        keeps or drops the event."""
        target = self._subject(load_id)
        snapshot = await target.graph.aget_state(_run_config(target.thread_id))
        wait = next(
            (
                item
                for item in snapshot.interrupts
                if is_wait(item.value) and kind in item.value["waiting_for"]
            ),
            None,
        )
        if wait is None:
            return None
        event = {"kind": kind, "payload": dict(payload or {})}
        self.audit.record("event.delivered", load_id=load_id, kind=kind)
        return await self._invoke(target, Command(resume={wait.id: event}))

    async def resume(self, thread_id: str, decisions: Mapping[str, Decision]) -> RunOutcome:
        target = await self._target(thread_id)
        snapshot = await target.graph.aget_state(_run_config(target.thread_id))
        pending = {item.id: item.value for item in snapshot.interrupts if not is_wait(item.value)}
        if not pending or set(decisions) - set(pending):
            unknown = sorted(set(decisions) - set(pending)) or ["(none pending)"]
            raise ValueError(f"no pending approval with id {', '.join(unknown)}")
        # Check every answer before resuming, so a bad one changes nothing.
        answers = {
            approval_id: self._answer(pending[approval_id], decision)
            for approval_id, decision in decisions.items()
        }
        for approval_id, decision in decisions.items():
            value = pending[approval_id]
            if value.get("runtime") != "anthropic":  # the Claude agent records its own
                self.audit.record(
                    "approval.decision",
                    thread_id=target.thread_id,
                    tool=value.get("name"),
                    approval_id=approval_id,
                    decision=decision.type,
                    message=decision.message,
                    args=decision.args or value.get("args"),
                )
        return await self._invoke(target, Command(resume=answers))

    async def status(self, thread_id: str) -> RunOutcome | None:
        target = await self._target(thread_id)
        snapshot = await target.graph.aget_state(_run_config(target.thread_id))
        if not snapshot.values:
            return None
        return self._outcome(target, snapshot.values, list(snapshot.interrupts), _error(snapshot))

    # --- threads ---------------------------------------------------------------------

    def _inbound(self, thread_id: str) -> _Target:
        return _Target(self.graph, thread_id, VALUES, {})

    def _load(self, load_id: str, carried: Mapping[str, Any] | None = None) -> _Target:
        thread = load_thread_id(self.config.tenant_id, load_id)
        return _Target(self.lifecycle, thread, LOAD_VALUES, carried or {})

    def _subject(self, subject: str) -> _Target:
        if is_truck_subject(subject):
            thread = truck_thread_id(self.config.tenant_id, subject)
            return _Target(self.trucks, thread, TRUCK_VALUES, {})
        return self._load(subject)

    async def _target(self, thread_id: str) -> _Target:
        if is_load_thread(thread_id):
            return _Target(self.lifecycle, thread_id, LOAD_VALUES, {})
        if is_truck_thread(thread_id):
            return _Target(self.trucks, thread_id, TRUCK_VALUES, {})
        snapshot = await self.graph.aget_state(_run_config(thread_id))
        values = snapshot.values or {}
        if values.get("load_thread") and values.get("load_id"):
            carried = {k: v for k in VALUES if (v := values.get(k)) is not None}
            return self._load(values["load_id"], carried)
        return self._inbound(thread_id)

    async def _hand_over(self, outcome: RunOutcome) -> RunOutcome:
        """An email that brought a tender continues as its load's run."""
        load_id = outcome.values.get("load_id")
        if outcome.status != "finished" or not outcome.values.get("load_thread") or not load_id:
            return outcome
        started = await self.start_load(load_id)
        return started.model_copy(update={"values": {**outcome.values, **started.values}})

    async def _invoke(self, target: _Target, payload: Any) -> RunOutcome:
        config = _run_config(target.thread_id)
        try:
            result = await target.graph.ainvoke(payload, config)
        except RUN_FAILURES as exc:
            snapshot = await target.graph.aget_state(config)
            return self._outcome(target, snapshot.values, [], str(exc))
        return self._outcome(target, result, result.get("__interrupt__") or [])

    # --- conversions ---------------------------------------------------------------

    def _allowed(self, value: Mapping[str, Any]) -> list[str]:
        if "allowed_decisions" in value:
            return list(value["allowed_decisions"])
        policy = self.config.policies.policy_for(value["name"], external=True)
        return [d for d in policy.allowed_decisions if d != "respond"]

    def _answer(self, value: Mapping[str, Any], decision: Decision) -> dict[str, Any]:
        if decision.type not in self._allowed(value):
            raise ValueError(f"'{decision.type}' is not allowed for {value['name']}")
        if decision.type == "edit" and value["name"] in self.tools:
            self.tools[value["name"]].validate(decision.args or {})  # ToolError if invalid
        if value.get("runtime") == "anthropic":
            return decision.model_dump(mode="json")
        # LangChain HumanInTheLoopMiddleware decision format
        if decision.type == "approve":
            return {"type": "approve"}
        if decision.type == "reject":
            answer: dict[str, Any] = {"type": "reject"}
            if decision.message:
                answer["message"] = decision.message
            return answer
        edited = decision.args if decision.args is not None else value["args"]
        return {"type": "edit", "edited_action": {"name": value["name"], "args": edited}}

    def _outcome(
        self,
        target: _Target,
        values: Mapping[str, Any],
        interrupts: list[Any],
        error: str | None = None,
    ) -> RunOutcome:
        approvals = [
            ApprovalRequest(
                id=item.id,
                action=item.value["name"],
                args=item.value["args"],
                description=item.value.get("description")
                or approval_description(
                    self.config.policies, item.value["name"], item.value["args"]
                ),
                allowed_decisions=self._allowed(item.value),
                card=item.value.get("card"),
            )
            for item in interrupts
            if not is_wait(item.value)
        ]
        waits = [item.value for item in interrupts if is_wait(item.value)]
        waiting = [kind for wait in waits for kind in wait["waiting_for"]]
        if error:
            status = "failed"
        elif approvals:
            status = "paused"
        else:
            status = "waiting" if waiting else "finished"
        own = {k: v for k in target.keys if (v := values.get(k)) is not None}
        return RunOutcome(
            thread_id=target.thread_id,
            runtimes=dict(self.runtimes),
            status=status,
            approvals=approvals,
            waiting_for=waiting,
            values={**target.carried, **own},
            error=error,
        )


@asynccontextmanager
async def open_flow(
    config: TenantConfig,
    *,
    state_url: str,
    runtime: AgentRuntime | None = None,
    offline: bool = False,
    prefer_llm: bool = False,
    providers: Providers | None = None,
    audit: AuditSink | None = None,
    model_factory: ModelFactory | None = None,
    anthropic_client: AsyncAnthropic | None = None,
    idempotency: IdempotencyStore | None = None,
    services: InboundServices | None = None,
) -> AsyncIterator[TenderFlow]:
    """`state_url`: the LangGraph checkpointer (memory | sqlite:///path | postgresql://...).

    `runtime` overrides the tenant config for every agent. `offline` swaps models
    for deterministic scripts: a fake chat model (langchain runtime) and a fake
    Messages API behind the real SDK client (anthropic runtime). No network, no keys.
    """
    if offline:
        if model_factory is None:
            from dispatch.runtime_langchain.scripted import offline_model_factory

            model_factory = offline_model_factory
        if anthropic_client is None:
            from dispatch.testing.fake_anthropic import FakeAnthropicAPI

            anthropic_client = FakeAnthropicAPI().client()
    async with open_checkpointer(state_url) as checkpointer:
        yield TenderFlow(
            config,
            providers or build_providers(config),
            checkpointer,
            runtime=runtime,
            model_factory=model_factory,
            anthropic_client=anthropic_client,
            audit=audit,
            prefer_llm=prefer_llm,
            idempotency=idempotency,
            services=services,
        )
