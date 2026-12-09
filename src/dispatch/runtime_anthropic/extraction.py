"""Structured output with Claude: native JSON schema output, no tools."""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from dispatch.extraction import ExtractedLoad
from dispatch.extraction.attachments import ModelInput
from dispatch.flows.tender import LlmExtractor
from dispatch.runtime_anthropic.client import ClaudeTruncatedError, check_stop, stream_message


def user_content(data: str | ModelInput) -> str | list[dict[str, Any]]:
    """Images first (each after its label), then the text: Claude reads images natively."""
    if isinstance(data, str):
        return data
    content: list[dict[str, Any]] = []
    for number, image in enumerate(data.images, 1):
        content.append({"type": "text", "text": f"Image {number}: {image.label}"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": image.mime_type,
                       "data": base64.b64encode(image.data).decode()},
        })  # fmt: skip
    content.append({"type": "text", "text": data.text})
    return content


def claude_structured[T: BaseModel](
    client: AsyncAnthropic, params: dict[str, Any], schema: type[T], *, agent: str
) -> Callable[[str | ModelInput], Awaitable[T]]:
    async def call(data: str | ModelInput) -> T:
        message = await stream_message(
            client,
            params,
            messages=[{"role": "user", "content": user_content(data)}],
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
