"""Agents with tools for the langchain runtime, built with `create_agent`.

Extraction has no tools and is a single structured call: see `extraction.py`.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from dispatch.flows.tender import AgentSpec
from dispatch.infra.audit import AuditSink
from dispatch.infra.idempotency import IdempotencyStore
from dispatch.policies import PolicySet
from dispatch.prompts import load_prompt
from dispatch.runtime_langchain.middleware import guard_middleware, policy_middleware
from dispatch.runtime_langchain.tools import to_langchain
from dispatch.tools import Tool


def build_tool_agent(
    spec: AgentSpec,
    model: BaseChatModel,
    tools: list[Tool],
    *,
    company: str,
    policies: PolicySet,
    audit: AuditSink,
    idempotency: IdempotencyStore,
) -> Any:
    lc_tools = [to_langchain(t) for t in tools]
    computers = {t.name: t.policy_args for t in tools if t.policy_args is not None}
    return create_agent(
        model=model,
        tools=lc_tools,
        system_prompt=load_prompt(spec.prompt, company=company),
        middleware=[
            *policy_middleware(
                policies, lc_tools, audit=audit, idempotency=idempotency, computers=computers
            ),
            *guard_middleware(model_calls=spec.max_model_calls, tool_calls=spec.max_tool_calls),
        ],
        name=spec.name,
    )
