"""Structured extraction with Claude: native JSON schema output, no tools."""

from __future__ import annotations

from typing import Any

from anthropic import AsyncAnthropic

from dispatch.extraction import ExtractedLoad
from dispatch.flows.tender import LlmExtractor
from dispatch.runtime_anthropic.client import ClaudeTruncatedError, check_stop, stream_message


def claude_extractor(client: AsyncAnthropic, params: dict[str, Any]) -> LlmExtractor:
    async def extract(text: str) -> ExtractedLoad:
        message = await stream_message(
            client,
            params,
            messages=[{"role": "user", "content": text}],
            output_format=ExtractedLoad,
        )
        check_stop("extraction", message)
        parsed = message.parsed_output
        if not isinstance(parsed, ExtractedLoad):
            raise ClaudeTruncatedError("extraction: no structured output in the response")
        return parsed

    return extract
