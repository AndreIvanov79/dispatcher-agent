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

import base64
from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from dispatch.config import LangChainModelConfig
from dispatch.extraction import ExtractedLoad
from dispatch.extraction.attachments import ModelInput
from dispatch.flows.tender import EXTRACTION_MAX_MODEL_CALLS, LlmExtractor
from dispatch.prompts import load_prompt

METHODS = {"provider": "json_schema", "tool": "function_calling"}


class StructuredOutputError(RuntimeError):
    """The model gave no valid structured answer after every attempt."""


ExtractionError = StructuredOutputError  # the name the tender flow has used


def human_message(data: str | ModelInput) -> HumanMessage:
    """The user turn: text, or images (each with its label) followed by the text.
    LangChain's standard image blocks; each integration converts them (ChatOpenAI to
    `image_url` data URLs, as OpenAI-compatible providers such as Qwen expect)."""
    if isinstance(data, str):
        return HumanMessage(data)
    content: list[str | dict[str, Any]] = []
    for number, image in enumerate(data.images, 1):
        content.append({"type": "text", "text": f"Image {number}: {image.label}"})
        content.append({"type": "image", "base64": base64.b64encode(image.data).decode(),
                        "mime_type": image.mime_type})  # fmt: skip
    content.append({"type": "text", "text": data.text})
    return HumanMessage(content=content)


def langchain_structured[T: BaseModel](
    model: BaseChatModel,
    cfg: LangChainModelConfig,
    schema: type[T],
    system_prompt: str,
    *,
    agent: str,
    attempts: int = EXTRACTION_MAX_MODEL_CALLS,
) -> Callable[[str | ModelInput], Awaitable[T]]:
    kwargs: dict[str, Any] = {}
    if cfg.structured_output in METHODS:
        kwargs["method"] = METHODS[cfg.structured_output]
    structured = model.with_structured_output(schema, include_raw=True, **kwargs)
    system = SystemMessage(system_prompt)

    async def call(data: str | ModelInput) -> T:
        error: Any = None
        user = human_message(data)
        for _ in range(attempts):  # retry only unparseable answers
            try:
                result = cast(dict[str, Any], await structured.ainvoke([system, user]))
            except Exception as exc:
                if kwargs.get("method") == "json_schema" and "json_object" in str(exc):
                    # e.g. qwen3.6-plus: JSON schema taken as plain JSON mode, schema ignored
                    raise StructuredOutputError(
                        f"{agent}: {cfg.model} does not support JSON-schema output; "
                        f"set `structured_output: tool` for it ({exc})"
                    ) from exc
                raise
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
