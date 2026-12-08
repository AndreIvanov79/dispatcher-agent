"""Inbound tender flow on LangGraph, with a runtime chosen per agent.

    extract → (brokered tender?) → price → shipper_desk → (accepted?) → loadboard → END

LangGraph owns the flow: state, checkpoints, and the pause while a dispatcher
decides. Each agent step runs on the runtime the tenant picked:

- `langchain`: a `create_agent` graph inside the node. A tool call that needs
  approval raises `interrupt()` inside the agent and pauses this graph.
- `anthropic`: a Claude agent loop on the Anthropic SDK inside the node. When it
  needs approval it returns its state (`AgentRun`, kept in the graph state) and
  the graph moves to an approval node that raises `interrupt()`; the decision
  takes it back to the agent node, which continues the same conversation.

Either way a paused run lives in the checkpointer, and `resume` continues it from
any process.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from anthropic import AsyncAnthropic
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from dispatch.config import AGENTS, AgentRuntime, TenantConfig
from dispatch.flows import tender
from dispatch.flows.base import ApprovalRequest, Decision, RunOutcome
from dispatch.infra.audit import AuditSink, MemoryAuditLog
from dispatch.infra.checkpointer import open_checkpointer
from dispatch.infra.idempotency import IdempotencyStore, MemoryIdempotencyStore
from dispatch.ports.mail import MailMessage
from dispatch.prompts import load_prompt
from dispatch.registry import Providers, build_providers
from dispatch.runtime_anthropic.agent import AgentRun, ClaudeAgent
from dispatch.runtime_anthropic.client import (
    ClaudeRefusalError,
    ClaudeTruncatedError,
    make_client,
    request_params,
)
from dispatch.runtime_anthropic.extraction import claude_extractor
from dispatch.runtime_langchain.agents import build_tool_agent
from dispatch.runtime_langchain.extraction import ExtractionError, langchain_extractor
from dispatch.runtime_langchain.middleware import approval_description
from dispatch.runtime_langchain.models import build_chat_model
from dispatch.tools import Tool, build_tools

ModelFactory = Callable[[str], BaseChatModel]
VALUES = (
    "load_id",
    "document_type",
    "extraction_source",
    "tender_decision",
    "desk_summary",
    "posting_summary",
)
# Errors that end a run as "failed" instead of crashing the caller.
RUN_FAILURES = (ClaudeRefusalError, ClaudeTruncatedError, ModelRefusalError, ExtractionError)


def _merge(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """Per-agent dict channel: updates merge by agent name; None resets it."""
    return {} if new is None else {**(old or {}), **new}


class TenderState(TypedDict, total=False):
    email: dict[str, Any]
    load_id: str | None
    document_type: str | None
    extraction_source: str | None
    tender_decision: str | None
    desk_summary: str | None
    posting_summary: str | None
    # anthropic runtime: agent name → AgentRun (JSON), and decisions waiting for it
    claude_runs: Annotated[dict[str, Any], _merge]
    claude_decisions: Annotated[dict[str, Any], _merge]


@dataclass(frozen=True)
class AgentStep:
    spec: tender.AgentSpec
    task: Callable[[str], str]
    finish: Callable[[TenderState, str], Awaitable[TenderState]]


def _final_text(result: dict[str, Any]) -> str:
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and message.text:
            return message.text
    return ""


def _run_config(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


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
    ) -> None:
        self.config = config
        self.providers = providers
        self.runtimes: dict[str, AgentRuntime] = {
            agent: runtime or config.runtime_for(agent) for agent in AGENTS
        }
        self.audit = audit or MemoryAuditLog()
        self.idempotency = idempotency or MemoryIdempotencyStore()
        self.ctx = tender.TenderContext(config, providers, prefer_llm)
        names = dict.fromkeys(n for s in (tender.SHIPPER_DESK, tender.LOADBOARD) for n in s.tools)
        self.tools: dict[str, Tool] = {t.name: t for t in build_tools(providers, config, names)}
        self._model_factory = model_factory or (
            lambda agent: build_chat_model(config.langchain.model_for(agent))
        )
        self._client = anthropic_client
        self.graph = self._build_graph(checkpointer)

    # --- runtime plumbing ----------------------------------------------------------

    def _claude_client(self) -> AsyncAnthropic:
        if self._client is None:
            self._client = make_client(self.config.anthropic)
        return self._client

    def _claude_params(self, agent: str, system: str) -> dict[str, Any]:
        settings = self.config.anthropic
        return request_params(settings.model_for(agent), settings, system=system)

    def _extractor(self) -> tender.LlmExtractor:
        if self.runtimes["extraction"] == "anthropic":
            params = self._claude_params("extraction", load_prompt("extraction"))
            return claude_extractor(self._claude_client(), params)
        return langchain_extractor(
            self._model_factory("extraction"), self.config.langchain.model_for("extraction")
        )

    def _add_agent_step(
        self,
        graph: StateGraph[Any],
        step: AgentStep,
        route: Callable[[TenderState], str],
        destinations: list[str],
    ) -> None:
        name = step.spec.name
        tools = [self.tools[n] for n in step.spec.tools if n in self.tools]
        company = self.config.company.name

        if self.runtimes[name] == "langchain":
            lc_agent = build_tool_agent(
                step.spec,
                self._model_factory(name),
                tools,
                company=company,
                policies=self.config.policies,
                audit=self.audit,
                idempotency=self.idempotency,
            )

            async def lc_node(state: TenderState) -> TenderState:
                task = step.task(state["load_id"] or "")
                result = await lc_agent.ainvoke({"messages": [HumanMessage(task)]})
                return await step.finish(state, _final_text(result))

            graph.add_node(name, lc_node)
            graph.add_conditional_edges(name, route, destinations)
            return

        system = load_prompt(step.spec.prompt, company=company)
        claude = ClaudeAgent(
            name=name,
            system=system,
            tools=tools,
            client=self._claude_client(),
            params=self._claude_params(name, system),
            policies=self.config.policies,
            audit=self.audit,
            idempotency=self.idempotency,
            max_model_calls=step.spec.max_model_calls,
            max_tool_calls=step.spec.max_tool_calls,
        )
        approval = f"{name}_approval"

        async def claude_node(state: TenderState, config: RunnableConfig) -> TenderState:
            saved = (state.get("claude_runs") or {}).get(name)
            run = (
                AgentRun.model_validate(saved)
                if saved
                else claude.start(step.task(state["load_id"] or ""))
            )
            raw = (state.get("claude_decisions") or {}).get(name) or {}
            decisions = {k: Decision.model_validate(v) for k, v in raw.items()}
            thread_id = config["configurable"]["thread_id"]
            result = await claude.run(run, thread_id=thread_id, decisions=decisions)
            update: TenderState = {
                "claude_runs": {name: result.model_dump(mode="json")},
                "claude_decisions": {name: {}},
            }
            if result.status == "done":
                update.update(await step.finish(state, result.final_text))
            return update

        async def ask(state: TenderState) -> TenderState:
            # Only interrupts happen here, so replaying this node on resume is safe.
            decisions: dict[str, Any] = {}
            for call in state["claude_runs"][name]["pending"]:
                answer = interrupt(
                    {
                        "type": "tool_approval",
                        "runtime": "anthropic",
                        "tool_call_id": call["id"],
                        "name": call["name"],
                        "args": call["args"],
                        "description": call["description"],
                        "allowed_decisions": call["allowed_decisions"],
                    }
                )
                decisions[call["id"]] = Decision.model_validate(answer).model_dump(mode="json")
            return {"claude_decisions": {name: decisions}}

        def after(state: TenderState) -> str:
            paused = state["claude_runs"][name]["status"] == "paused"
            return approval if paused else route(state)

        graph.add_node(name, claude_node)
        graph.add_node(approval, ask)
        graph.add_conditional_edges(name, after, [approval, *destinations])
        graph.add_edge(approval, name)

    # --- graph ---------------------------------------------------------------------

    def _build_graph(self, checkpointer: BaseCheckpointSaver | None) -> Any:
        ctx = self.ctx
        llm_extract = self._extractor()

        async def extract(state: TenderState) -> TenderState:
            email = MailMessage.model_validate(state["email"])
            values = await tender.extract(ctx, email, llm_extract)
            return TenderState(**values)  # type: ignore[typeddict-item]

        async def price(state: TenderState) -> TenderState:
            await tender.price(ctx, state["load_id"] or "")
            return {}

        async def after_extract(state: TenderState) -> str:
            return "price" if await tender.is_open_tender(ctx, state["load_id"] or "") else END

        async def finish_desk(state: TenderState, text: str) -> TenderState:
            decision = await tender.tender_decision(ctx, state["load_id"] or "")
            return {"tender_decision": decision, "desk_summary": text}

        async def finish_post(state: TenderState, text: str) -> TenderState:
            return {"posting_summary": text}

        def after_desk(state: TenderState) -> str:
            return "loadboard" if state.get("tender_decision") == "accepted" else END

        graph = StateGraph(TenderState)
        graph.add_node("extract", extract)
        graph.add_node("price", price)
        graph.add_edge(START, "extract")
        graph.add_conditional_edges("extract", after_extract, ["price", END])
        graph.add_edge("price", "shipper_desk")
        self._add_agent_step(
            graph,
            AgentStep(tender.SHIPPER_DESK, tender.desk_task, finish_desk),
            after_desk,
            ["loadboard", END],
        )
        self._add_agent_step(
            graph, AgentStep(tender.LOADBOARD, tender.post_task, finish_post), lambda _: END, [END]
        )
        return graph.compile(checkpointer=checkpointer, name="tender")

    # --- API for UIs ---------------------------------------------------------------

    async def start(self, thread_id: str, email: MailMessage) -> RunOutcome:
        # A new run on an existing thread starts clean.
        reset: dict[str, Any] = dict.fromkeys(VALUES)
        reset.update(claude_runs=None, claude_decisions=None, email=email.model_dump(mode="json"))
        return await self._invoke(thread_id, reset)

    async def resume(self, thread_id: str, decisions: Mapping[str, Decision]) -> RunOutcome:
        snapshot = await self.graph.aget_state(_run_config(thread_id))
        pending = {item.id: item.value for item in snapshot.interrupts}
        if not pending or set(decisions) - set(pending):
            unknown = sorted(set(decisions) - set(pending)) or ["(none pending)"]
            raise ValueError(f"no pending approval with id {', '.join(unknown)}")
        # Check every answer before resuming, so a bad one changes nothing.
        answers = {
            approval_id: self._answer(pending[approval_id], decision)
            for approval_id, decision in decisions.items()
        }
        return await self._invoke(thread_id, Command(resume=answers))

    async def status(self, thread_id: str) -> RunOutcome | None:
        snapshot = await self.graph.aget_state(_run_config(thread_id))
        if not snapshot.values:
            return None
        error = next((str(t.error) for t in snapshot.tasks if getattr(t, "error", None)), None)
        return self._outcome(thread_id, snapshot.values, list(snapshot.interrupts), error)

    async def _invoke(self, thread_id: str, payload: Any) -> RunOutcome:
        try:
            result = await self.graph.ainvoke(payload, _run_config(thread_id))
        except RUN_FAILURES as exc:
            snapshot = await self.graph.aget_state(_run_config(thread_id))
            return self._outcome(thread_id, snapshot.values, [], str(exc))
        return self._outcome(thread_id, result, result.get("__interrupt__") or [])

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
        thread_id: str,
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
            )
            for item in interrupts
        ]
        status = "failed" if error else ("paused" if approvals else "finished")
        return RunOutcome(
            thread_id=thread_id,
            runtimes=dict(self.runtimes),
            status=status,
            approvals=approvals,
            values={k: v for k in VALUES if (v := values.get(k)) is not None},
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
        )
