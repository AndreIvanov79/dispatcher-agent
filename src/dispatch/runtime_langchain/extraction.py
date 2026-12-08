"""Structured extraction on any LangChain chat model: one call, no tools.

The extraction step reads untrusted email text and has no tools (quarantine), so it is a
single structured-output call, as on the anthropic runtime, not an agent loop. Each
integration's `with_structured_output` speaks its provider's dialect. (An agent built
with `create_agent` and no tools sends `tools: []`, which some OpenAI-compatible
providers, Alibaba Cloud among them, reject.)

    structured_output: provider → method="json_schema"   (native JSON schema)
                       tool     → method="function_calling" (a forced tool call)
                       auto     → the integration's default
"""

from __future__ import annotations

from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from dispatch.config import LangChainModelConfig
from dispatch.extraction import ExtractedLoad
from dispatch.flows.tender import EXTRACTION_MAX_MODEL_CALLS, LlmExtractor
from dispatch.prompts import load_prompt

METHODS = {"provider": "json_schema", "tool": "function_calling"}


class ExtractionError(RuntimeError):
    """The model gave no valid ExtractedLoad after every attempt."""


def langchain_extractor(model: BaseChatModel, cfg: LangChainModelConfig) -> LlmExtractor:
    kwargs: dict[str, Any] = {}
    if cfg.structured_output in METHODS:
        kwargs["method"] = METHODS[cfg.structured_output]
    structured = model.with_structured_output(ExtractedLoad, include_raw=True, **kwargs)
    system = SystemMessage(load_prompt("extraction"))

    async def extract(text: str) -> ExtractedLoad:
        error: Any = None
        for _ in range(EXTRACTION_MAX_MODEL_CALLS):  # retry only unparseable answers
            result = cast(dict[str, Any], await structured.ainvoke([system, HumanMessage(text)]))
            parsed = result["parsed"]
            if isinstance(parsed, ExtractedLoad):
                return parsed
            error = result["parsing_error"] or (
                "the model answered without the requested structured output"
            )
        raise ExtractionError(
            f"extraction: no valid ExtractedLoad after {EXTRACTION_MAX_MODEL_CALLS} attempts: "
            f"{error}"
        )

    return extract
