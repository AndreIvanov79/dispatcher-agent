"""One-call structured agents (intake, extraction) on the agent's configured runtime."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from anthropic import AsyncAnthropic
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from dispatch.config import AgentRuntime, TenantConfig
from dispatch.prompts import load_prompt
from dispatch.runtime_anthropic.client import request_params
from dispatch.runtime_anthropic.extraction import claude_structured
from dispatch.runtime_langchain.extraction import langchain_structured

ModelFactory = Callable[[str], BaseChatModel]


def structured_call[T: BaseModel](
    agent: str,
    schema: type[T],
    *,
    config: TenantConfig,
    runtime: AgentRuntime,
    model_factory: ModelFactory,
    claude_client: Callable[[], AsyncAnthropic],
) -> Callable[[str], Awaitable[T]]:
    """`agent` names the prompt (prompts/<agent>.md) and the model settings."""
    prompt = load_prompt(agent)
    if runtime == "anthropic":
        settings = config.anthropic
        params = request_params(settings.model_for(agent), settings, system=prompt)
        return claude_structured(claude_client(), params, schema, agent=agent)
    return langchain_structured(
        model_factory(agent), config.langchain.model_for(agent), schema, prompt, agent=agent
    )
