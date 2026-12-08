"""Provider presets: a model id plus a key in .env is enough (no network).

OpenAI-compatible presets run the real ChatOpenAI client through the extractor
against a mock HTTP server, so the endpoint, the key and the structured-output request
are what the provider would actually receive. Whether a provider accepts that request
is only known from a live call (`make test-live` with DISPATCH_TEST_MODEL).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from dispatch.config import LangChainModelConfig
from dispatch.runtime_langchain.extraction import langchain_extractor
from dispatch.runtime_langchain.models import build_chat_model
from dispatch.runtime_langchain.providers import PRESETS
from tests.conftest import fixture_text, golden, make_config

PAYLOAD = golden("tender_starred_anon")["expected"]

OPENAI_COMPATIBLE = {
    "alibaba:qwen-plus": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
    "zai:glm-5.1": "https://api.z.ai/api/paas/v4/chat/completions",
    "mimo:mimo-v2.5-pro": "https://api.xiaomimimo.com/v1/chat/completions",
    "venice:some-model": "https://api.venice.ai/api/v1/chat/completions",
}

NATIVE = {
    "deepseek:deepseek-chat": "ChatDeepSeek",
    "mistralai:mistral-large-latest": "ChatMistralAI",
    "openrouter:qwen/qwen3-max": "ChatOpenRouter",
    "meta:some-model": "ChatMetaModel",
}


def _secrets(model: Any) -> set[str]:
    return {
        v.get_secret_value()
        for name in type(model).model_fields
        if isinstance(v := getattr(model, name, None), SecretStr)
    }


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values = {p.api_key_env: f"key-{p.name}" for p in PRESETS.values()}
    for env, value in values.items():
        monkeypatch.setenv(env, value)
    return values


class MockProvider:
    """Answers chat completions the way the request asks: JSON content or a tool call."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        if body.get("response_format"):
            message: dict[str, Any] = {"role": "assistant", "content": json.dumps(PAYLOAD)}
            finish = "stop"
        else:
            call = {"name": "ExtractedLoad", "arguments": json.dumps(PAYLOAD)}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
            }
            finish = "tool_calls"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    @property
    def body(self) -> dict[str, Any]:
        return dict(json.loads(self.requests[-1].content))


@pytest.mark.parametrize(("model", "url"), OPENAI_COMPATIBLE.items())
async def test_openai_compatible_presets_on_the_wire(
    model: str, url: str, keys: dict[str, str]
) -> None:
    server = MockProvider()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    cfg = make_config(
        langchain={
            "agents": {"default": {"model": model, "options": {"http_async_client": client}}}
        }
    ).langchain.model_for("extraction")
    preset = PRESETS[model.split(":")[0]]

    extract = langchain_extractor(build_chat_model(cfg), cfg)
    got = await extract(fixture_text("tender_starred_anon.txt"))

    assert got.shipment_id == "30100001"
    request = server.requests[-1]
    assert str(request.url) == url
    assert request.headers["authorization"] == f"Bearer {keys[preset.api_key_env]}"
    assert server.body["model"] == model.split(":", 1)[1]
    # Alibaba Cloud answers `tools: []` with 400 ("[] is too short - 'tools'"), seen live
    assert "tools" not in server.body
    assert server.body["response_format"]["type"] == "json_schema"


async def test_tool_mode_sends_one_forced_tool(keys: dict[str, str]) -> None:
    """`structured_output: tool`, for providers without JSON schema support."""
    server = MockProvider()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    cfg = LangChainModelConfig(
        model="zai:glm-5.1", structured_output="tool", options={"http_async_client": client}
    ).resolved()
    got = await langchain_extractor(build_chat_model(cfg), cfg)("tender")
    assert got.shipment_id == "30100001"
    assert [t["function"]["name"] for t in server.body["tools"]] == ["ExtractedLoad"]
    assert server.body["tool_choice"]["function"]["name"] == "ExtractedLoad"
    assert "response_format" not in server.body


@pytest.mark.parametrize(("model", "cls"), NATIVE.items())
def test_native_presets_build_their_integration(model: str, cls: str, keys: dict[str, str]) -> None:
    built = build_chat_model(LangChainModelConfig(model=model))
    preset = PRESETS[model.split(":")[0]]
    assert type(built).__name__ == cls
    assert keys[preset.api_key_env] in _secrets(built)


def test_explicit_settings_override_the_preset(keys: dict[str, str]) -> None:
    beijing = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    cfg = LangChainModelConfig(
        model="alibaba:qwen-plus",
        base_url=beijing,
        api_key_env="DASHSCOPE_CN_KEY",
        structured_output="tool",
    ).resolved()
    assert (cfg.provider, cfg.model, cfg.base_url) == ("openai", "qwen-plus", beijing)
    assert (cfg.api_key_env, cfg.structured_output) == ("DASHSCOPE_CN_KEY", "tool")
    assert cfg.resolved() == cfg


def test_aliases_and_untouched_models() -> None:
    assert LangChainModelConfig(model="glm:glm-5.1").resolved().api_key_env == "ZAI_API_KEY"
    assert LangChainModelConfig(model="dashscope:qwen-max").resolved().provider == "openai"
    local = LangChainModelConfig(model="ollama:qwen3:8b")
    assert local.resolved() == local


def test_missing_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError, match=r"DASHSCOPE_API_KEY is not set \(put the key"):
        build_chat_model(LangChainModelConfig(model="alibaba:qwen-plus"))


def test_openrouter_routes_only_to_endpoints_supporting_the_request(
    keys: dict[str, str],
) -> None:
    cfg = LangChainModelConfig(model="openrouter:openrouter/free").resolved()
    assert cfg.options == {"openrouter_provider": {"require_parameters": True}}
    built = build_chat_model(cfg)
    assert built.openrouter_provider == {"require_parameters": True}  # type: ignore[attr-defined]
    mine = {"openrouter_provider": {"order": ["deepinfra"]}, "temperature": 0}
    assert LangChainModelConfig(model="openrouter:x", options=mine).resolved().options == mine
