"""Structured output with Claude: native JSON schema output, no tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from dispatch.extraction import ExtractedLoad
from dispatch.flows.tender import LlmExtractor
from dispatch.runtime_anthropic.client import ClaudeTruncatedError, check_stop, stream_message


def claude_structured[T: BaseModel](
    client: AsyncAnthropic, params: dict[str, Any], schema: type[T], *, agent: str
) -> Callable[[str], Awaitable[T]]:
    async def call(text: str) -> T:
        message = await stream_message(
            client,
            params,
            messages=[{"role": "user", "content": text}],
            output_format=schema,
        )
        check_stop(agent, message)
        parsed = message.parsed_output
        if not isinstance(parsed, schema):
            raise ClaudeTruncatedError(f"{agent}: no structured output in the response")
        return parsed

    return call


def claude_extractor(client: AsyncAnthropic, params: dict[str, Any]) -> LlmExtractor:
    return claude_structured(client, params, ExtractedLoad, agent="extraction")
