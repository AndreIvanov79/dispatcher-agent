"""One-call structured agents (intake, extraction) on the agent's configured runtime."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from anthropic import AsyncAnthropic
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from dispatch.config import AgentRuntime, TenantConfig
from dispatch.extraction.attachments import ModelInput
from dispatch.prompts import load_prompt
from dispatch.runtime_anthropic.client import request_params
from dispatch.runtime_anthropic.extraction import claude_structured
from dispatch.runtime_langchain.extraction import langchain_structured

ModelFactory = Callable[[str], BaseChatModel]


class StructuredAgent[T: BaseModel]:
    """A one-call structured agent that also says whether its model reads images."""

    def __init__(
        self, call: Callable[[str | ModelInput], Awaitable[T]], *, reads_images: bool
    ) -> None:
        self._call = call
        self.reads_images = reads_images

    async def __call__(self, data: str | ModelInput) -> T:
        return await self._call(data)


def structured_call[T: BaseModel](
    agent: str,
    schema: type[T],
    *,
    config: TenantConfig,
    runtime: AgentRuntime,
    model_factory: ModelFactory,
    claude_client: Callable[[], AsyncAnthropic],
) -> StructuredAgent[T]:
    """`agent` names the prompt (prompts/<agent>.md) and the model settings."""
    prompt = load_prompt(agent)
    if runtime == "anthropic":  # every current Claude model reads images
        settings = config.anthropic
        params = request_params(settings.model_for(agent), settings, system=prompt)
        call = claude_structured(claude_client(), params, schema, agent=agent)
        return StructuredAgent(call, reads_images=True)
    cfg = config.langchain.model_for(agent)
    call = langchain_structured(model_factory(agent), cfg, schema, prompt, agent=agent)
    return StructuredAgent(call, reads_images=cfg.reads_images)
