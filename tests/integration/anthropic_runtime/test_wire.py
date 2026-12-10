"""What the anthropic runtime sends over the wire (scripted API, no network)."""

from __future__ import annotations

import itertools
from typing import Any

from dispatch.flows.base import Decision
from dispatch.flows.tender_graph import open_flow
from dispatch.runtime_anthropic.client import FALLBACK_BETA, THINKING_BINDING_BETA
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import fixed_extraction
from tests.conftest import fixture_text, golden, make_config, make_email

ANTHROPIC = {
    "agents": {
        "default": {"model": "claude-opus-5-5", "effort": "medium"},
        "shipper_desk": {"effort": "high"},
    }
}


async def _run_tender(api: FakeAnthropicAPI, **config: Any) -> None:
    cfg = make_config(agent_runtime="anthropic", anthropic=config or ANTHROPIC)
    async with open_flow(
        cfg, state_url="memory", anthropic_client=api.client(), prefer_llm=True
    ) as flow:
        outcome = await flow.start("w", make_email(fixture_text("tender_starred_anon.txt")))
        while outcome.status == "paused":
            approvals = {a.id: Decision(type="approve") for a in outcome.approvals}
            outcome = await flow.resume("w", approvals)
    assert outcome.status == "waiting"  # posted: waiting for offers


async def test_request_shape_for_claude_opus_5_5() -> None:
    api = FakeAnthropicAPI(extractor=fixed_extraction(golden("tender_starred_anon")["expected"]))
    await _run_tender(api)

    assert {r["model"] for r in api.requests} == {"claude-opus-5-5"}
    for body, headers in zip(api.requests, api.headers, strict=True):
        assert body["stream"] is True
        assert body["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert body["fallbacks"] == "default"
        assert body["cache_control"] == {"type": "ephemeral"}
        for absent in ("tool_choice", "temperature", "top_p", "top_k"):
            assert absent not in body
        assert set(headers["anthropic-beta"].split(",")) == {FALLBACK_BETA, THINKING_BINDING_BETA}

    effort = {r["output_config"]["effort"] for r in api.requests_for("shipper_desk")}
    assert effort == {"high"}
    assert {r["output_config"]["effort"] for r in api.requests_for("loadboard")} == {"medium"}


async def test_extraction_uses_native_structured_output_without_tools() -> None:
    api = FakeAnthropicAPI(extractor=fixed_extraction(golden("tender_starred_anon")["expected"]))
    await _run_tender(api)
    (extraction,) = api.requests_for("extraction")
    fmt = extraction["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert "shipment_id" in fmt["schema"]["properties"]
    assert "tools" not in extraction


async def test_tools_stream_eagerly_with_closed_schemas() -> None:
    api = FakeAnthropicAPI(extractor=fixed_extraction(golden("tender_starred_anon")["expected"]))
    await _run_tender(api)
    desk = api.requests_for("shipper_desk")[0]
    assert [t["name"] for t in desk["tools"]] == [
        "get_load",
        "get_market_rate",
        "accept_tender",
        "decline_tender",
    ]
    for tool in desk["tools"]:
        assert tool["eager_input_streaming"] is True
        assert tool["input_schema"]["type"] == "object"
        assert tool["input_schema"]["additionalProperties"] is False
        assert tool["description"]


async def test_conversation_is_append_only_across_pauses() -> None:
    """Thinking blocks are bound to the exact prefix: nothing earlier may change,
    including across an approval pause, and every block comes back as received."""
    api = FakeAnthropicAPI(extractor=fixed_extraction(golden("tender_starred_anon")["expected"]))
    await _run_tender(api)
    for agent in ("shipper_desk", "loadboard"):
        requests = api.requests_for(agent)
        assert len(requests) >= 3
        for before, after in itertools.pairwise(requests):
            assert after["system"] == before["system"]
            assert after["tools"] == before["tools"]
            assert after["messages"][: len(before["messages"])] == before["messages"]
        thinking = [
            block
            for message in requests[-1]["messages"]
            if message["role"] == "assistant"
            for block in message["content"]
            if block["type"] == "thinking"
        ]
        assert thinking and all(b["signature"].startswith(f"sig-{agent}-") for b in thinking)


async def test_refusal_fallback_can_be_turned_off() -> None:
    api = FakeAnthropicAPI(extractor=fixed_extraction(golden("tender_starred_anon")["expected"]))
    await _run_tender(api, agents={"default": {"refusal_fallback": False, "prompt_cache": False}})
    for body, headers in zip(api.requests, api.headers, strict=True):
        assert "fallbacks" not in body
        assert "cache_control" not in body
        assert headers["anthropic-beta"] == THINKING_BINDING_BETA
