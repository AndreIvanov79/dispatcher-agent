"""Structured output on any LangChain chat model: one call, no tools.

Intake and extraction read untrusted email text and have no tools (quarantine), so
each is a single structured-output call, as on the anthropic runtime, not an agent
loop. Each integration's `with_structured_output` speaks its provider's dialect. (An
agent built with `create_agent` and no tools sends `tools: []`, which some
OpenAI-compatible providers, Alibaba Cloud among them, reject.)

    structured_output: provider → method="json_schema"   (native JSON schema)
                       tool     → method="function_calling" (a forced tool call)
                       auto     → the integration's default
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from dispatch.config import LangChainModelConfig
from dispatch.extraction import ExtractedLoad
from dispatch.flows.tender import EXTRACTION_MAX_MODEL_CALLS, LlmExtractor
from dispatch.prompts import load_prompt

METHODS = {"provider": "json_schema", "tool": "function_calling"}


class StructuredOutputError(RuntimeError):
    """The model gave no valid structured answer after every attempt."""


ExtractionError = StructuredOutputError  # the name the tender flow has used


def langchain_structured[T: BaseModel](
    model: BaseChatModel,
    cfg: LangChainModelConfig,
    schema: type[T],
    system_prompt: str,
    *,
    agent: str,
    attempts: int = EXTRACTION_MAX_MODEL_CALLS,
) -> Callable[[str], Awaitable[T]]:
    kwargs: dict[str, Any] = {}
    if cfg.structured_output in METHODS:
        kwargs["method"] = METHODS[cfg.structured_output]
    structured = model.with_structured_output(schema, include_raw=True, **kwargs)
    system = SystemMessage(system_prompt)

    async def call(text: str) -> T:
        error: Any = None
        for _ in range(attempts):  # retry only unparseable answers
            result = cast(dict[str, Any], await structured.ainvoke([system, HumanMessage(text)]))
            parsed = result["parsed"]
            if isinstance(parsed, schema):
                return parsed
            error = result["parsing_error"] or (
                "the model answered without the requested structured output"
            )
        raise StructuredOutputError(
            f"{agent}: no valid {schema.__name__} after {attempts} attempts: {error}"
        )

    return call


def langchain_extractor(model: BaseChatModel, cfg: LangChainModelConfig) -> LlmExtractor:
    return langchain_structured(
        model, cfg, ExtractedLoad, load_prompt("extraction"), agent="extraction"
    )
