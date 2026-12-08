"""Messages API calls for the Anthropic runtime.

Request shape (current Claude models, Claude Opus 5.5 by default):
- thinking is adaptive and always on; `output_config.effort` sets its depth;
- no temperature/top_p/top_k and no forced `tool_choice` (both rejected);
- structured output goes through `output_config.format` (SDK `output_format`);
- `fallbacks: "default"` lets the API re-run a request declined by safety
  classifiers on Anthropic's recommended model, inside the same call;
- thinking blocks are bound to the conversation that produced them; the runtime only
  appends to a conversation, and `block_binding` says what to do if a prefix changed;
- top-level `cache_control` caches the growing conversation prefix;
- responses are streamed (long turns, no request timeouts) and tool inputs stream
  eagerly, so every tool input is validated client-side before it runs.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaContentBlock

from dispatch.config import AnthropicSettings, ClaudeModelConfig
from dispatch.tools import Tool

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
STREAM_ATTEMPTS = 3

# Block types a model produces internally; after a mid-output fallback the ones that
# precede the last `fallback` block must not be echoed back.
_ECHO_SAFE_BEFORE_FALLBACK = {"text", "fallback"}


class ClaudeRefusalError(RuntimeError):
    def __init__(self, agent: str, category: str | None, explanation: str | None) -> None:
        self.category = category
        detail = f" ({category})" if category else ""
        super().__init__(f"{agent}: Claude declined the request{detail}. {explanation or ''}")


class ClaudeTruncatedError(RuntimeError):
    pass


def make_client(settings: AnthropicSettings, **client_options: Any) -> AsyncAnthropic:
    """Credentials come from the environment (ANTHROPIC_API_KEY, or the SDK's other sources)."""
    options: dict[str, Any] = {"max_retries": 3, **client_options}
    if settings.base_url and "base_url" not in options:
        options["base_url"] = settings.base_url
    return AsyncAnthropic(**options)


def request_params(
    cfg: ClaudeModelConfig, settings: AnthropicSettings, *, system: str
) -> dict[str, Any]:
    thinking: dict[str, Any] = {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": settings.thinking_prefix_mismatch},
    }
    if cfg.thinking_display:
        thinking["display"] = cfg.thinking_display
    params: dict[str, Any] = {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "system": system,
        "thinking": thinking,
        "output_config": {"effort": cfg.effort},
        "betas": [THINKING_BINDING_BETA],
    }
    if cfg.refusal_fallback:
        params["betas"].append(FALLBACK_BETA)
        params["fallbacks"] = "default"
    if cfg.prompt_cache:
        params["cache_control"] = {"type": "ephemeral"}
    return params


def tool_params(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    # Fixed order and deterministic schemas: the tool list is part of the cached prefix
    # and of the prefix that thinking blocks are bound to.
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema(),
            "eager_input_streaming": True,
        }
        for t in tools
    ]


async def stream_message(
    client: AsyncAnthropic,
    params: dict[str, Any],
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    output_format: type[Any] | None = None,
) -> Any:
    """One streamed request; returns the final (parsed) message."""
    extra: dict[str, Any] = {"messages": messages}
    if tools:
        extra["tools"] = tools
    if output_format is not None:
        extra["output_format"] = output_format
    for attempt in range(1, STREAM_ATTEMPTS + 1):
        try:
            async with client.beta.messages.stream(**params, **extra) as stream:
                message = await stream.get_final_message()
        except ValueError as exc:
            # The SDK could not parse streamed JSON (tool input or structured output).
            # API errors are not ValueErrors and propagate unchanged.
            if attempt == STREAM_ATTEMPTS:
                raise
            log.warning(
                "unparseable streamed JSON, retrying (%s/%s): %s", attempt, STREAM_ATTEMPTS, exc
            )
            continue
        transformations = getattr(message, "input_transformations", None)
        if transformations:
            log.warning("API dropped replayed blocks: %s", transformations)
        return message
    raise AssertionError("unreachable")


def echo_blocks(content: Iterable[BetaContentBlock]) -> list[dict[str, Any]]:
    """Response content → blocks to append to the conversation, exactly as received.

    After a mid-output fallback, blocks the declined model produced before the last
    `fallback` block are dropped, except text; the `fallback` block stays in place.
    """
    blocks: list[dict[str, Any]] = []
    for block in content:
        data = block.to_dict(mode="json")
        data.pop("parsed_output", None)  # SDK-side parse result, not part of the API block
        blocks.append(data)
    last_fallback = max((i for i, b in enumerate(blocks) if b["type"] == "fallback"), default=-1)
    return [
        b
        for i, b in enumerate(blocks)
        if i >= last_fallback or b["type"] in _ECHO_SAFE_BEFORE_FALLBACK
    ]


def served_by_fallback(message: Any) -> bool:
    iterations = getattr(message.usage, "iterations", None) or []
    return any(getattr(it, "type", None) == "fallback_message" for it in iterations)


def check_stop(agent: str, message: Any) -> None:
    """Raise on refusals and truncation; never act on such a turn."""
    if message.stop_reason == "refusal":
        details = message.stop_details
        raise ClaudeRefusalError(
            agent,
            getattr(details, "category", None),
            getattr(details, "explanation", None),
        )
    if message.stop_reason == "max_tokens":
        raise ClaudeTruncatedError(
            f"{agent}: response hit max_tokens ({message.usage.output_tokens} tokens); "
            "raise anthropic.agents.<agent>.max_tokens"
        )
