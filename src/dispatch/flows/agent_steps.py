"""Agent steps as LangGraph nodes, on the runtime each agent uses.

- `langchain`: a `create_agent` graph inside the node. A tool call that needs
  approval raises `interrupt()` inside the agent and pauses the graph.
- `anthropic`: a Claude agent loop on the Anthropic SDK inside the node. When it
  needs approval it returns its state (`AgentRun`, kept in the graph state) and the
  graph moves to an approval node that raises `interrupt()`; the decision takes it
  back to the agent node, which continues the same conversation.

Either way a paused run lives in the checkpointer and resumes from any process.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from anthropic import AsyncAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.types import interrupt

from dispatch.config import AgentRuntime, TenantConfig
from dispatch.flows import tender
from dispatch.flows.base import Decision
from dispatch.infra.audit import AuditSink
from dispatch.infra.idempotency import IdempotencyStore
from dispatch.prompts import load_prompt
from dispatch.runtime_anthropic.agent import AgentRun, ClaudeAgent
from dispatch.runtime_anthropic.client import request_params
from dispatch.runtime_langchain.agents import build_tool_agent
from dispatch.tools import Tool

ModelFactory = Callable[[str], BaseChatModel]
State = Any  # the graph's state: a TypedDict with load_id and the claude_* channels


def merge_runs(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """Per-agent dict channel: updates merge by agent name; None resets it."""
    return {} if new is None else {**(old or {}), **new}


@dataclass(frozen=True)
class AgentStep:
    spec: tender.AgentSpec
    task: Callable[[str], str]  # load id → the agent's task
    finish: Callable[[Any, str], Awaitable[Any]]  # (state, final text) → state update


def final_text(result: dict[str, Any]) -> str:
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and message.text:
            return message.text
    return ""


@dataclass
class AgentSteps:
    """Adds agent steps to graphs; holds what every step shares."""

    config: TenantConfig
    runtimes: Mapping[str, AgentRuntime]
    tools: Mapping[str, Tool]
    model_factory: ModelFactory
    claude_client: Callable[[], AsyncAnthropic]
    audit: AuditSink
    idempotency: IdempotencyStore

    def add(
        self,
        graph: StateGraph[Any],
        step: AgentStep,
        route: Callable[[Any], str] | Callable[[Any], Awaitable[str]],
        destinations: list[str],
    ) -> None:
        name = step.spec.name
        tools = [self.tools[n] for n in step.spec.tools if n in self.tools]
        company = self.config.company.name

        if self.runtimes[name] == "langchain":
            lc_agent = build_tool_agent(
                step.spec,
                self.model_factory(name),
                tools,
                company=company,
                policies=self.config.policies,
                audit=self.audit,
                idempotency=self.idempotency,
            )

            async def lc_node(state: State) -> State:
                task = step.task(state["load_id"] or "")
                result = await lc_agent.ainvoke({"messages": [HumanMessage(task)]})
                update: State = await step.finish(state, final_text(result))
                return update

            graph.add_node(name, lc_node)
            graph.add_conditional_edges(name, route, destinations)
            return

        system = load_prompt(step.spec.prompt, company=company)
        settings = self.config.anthropic
        claude = ClaudeAgent(
            name=name,
            system=system,
            tools=tools,
            client=self.claude_client(),
            params=request_params(settings.model_for(name), settings, system=system),
            policies=self.config.policies,
            audit=self.audit,
            idempotency=self.idempotency,
            max_model_calls=step.spec.max_model_calls,
            max_tool_calls=step.spec.max_tool_calls,
        )
        approval = f"{name}_approval"

        async def claude_node(state: State, config: RunnableConfig) -> State:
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
            update: State = {
                "claude_runs": {name: result.model_dump(mode="json")},
                "claude_decisions": {name: {}},
            }
            if result.status == "done":
                update.update(await step.finish(state, result.final_text))
            return update

        async def ask(state: State) -> State:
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

        async def after(state: State) -> str:
            if state["claude_runs"][name]["status"] == "paused":
                return approval
            target = route(state)
            return str(await target) if inspect.isawaitable(target) else target

        graph.add_node(name, claude_node)
        graph.add_node(approval, ask)
        graph.add_conditional_edges(name, after, [approval, *destinations])
        graph.add_edge(approval, name)
