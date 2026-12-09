"""Provider presets for the langchain runtime: `alibaba:qwen-plus` instead of hand-written
endpoints.

A preset fills in what the tenant would otherwise copy from the provider's docs: which
LangChain integration to load, the default endpoint and the environment variable that
holds the key. Anything set explicitly in the tenant config wins, so `base_url` still
switches regions (e.g. Alibaba Cloud Beijing) or plans (GLM Coding Plan, MiMo Token Plan).

Pure data, no LangChain imports: the config layer resolves presets at load time.

Model ids change often; take them from the provider's model list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

StructuredOutput = Literal["auto", "provider", "tool"]


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    title: str
    init_provider: str  # `model_provider` for init_chat_model
    api_key_env: str
    extra: str  # `uv sync --extra <extra>` installs the integration
    base_url: str | None = None  # None: the integration's own default endpoint
    # Used when the tenant leaves structured_output on `auto`. Only set where the
    # provider documents support; `auto` otherwise lets LangChain decide.
    structured_output: StructuredOutput = "auto"
    # Defaults for the integration's kwargs; the tenant's `options` win key by key.
    options: dict[str, Any] = field(default_factory=dict)


PRESETS: dict[str, ProviderPreset] = {
    p.name: p
    for p in (
        # OpenAI-compatible endpoints, served through langchain-openai.
        ProviderPreset(
            "alibaba",
            "Alibaba Cloud Model Studio (Qwen)",
            init_provider="openai",
            api_key_env="DASHSCOPE_API_KEY",
            extra="openai",
            # Singapore. Others: https://dashscope-us.aliyuncs.com/compatible-mode/v1 (Virginia),
            # https://dashscope.aliyuncs.com/compatible-mode/v1 (Beijing). Keys are per region.
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            # JSON-schema structured output works with qwen-plus (checked live). The vision
            # model qwen3.6-plus takes a JSON schema as plain JSON mode and ignores the
            # schema: give it `structured_output: tool` (a forced tool call, checked live).
            structured_output="provider",
        ),
        ProviderPreset(
            "zai",
            "Z.ai (GLM)",
            init_provider="openai",
            api_key_env="ZAI_API_KEY",
            extra="openai",
            # China: https://open.bigmodel.cn/api/paas/v4/
            # GLM Coding Plan: https://api.z.ai/api/coding/paas/v4/
            base_url="https://api.z.ai/api/paas/v4/",
        ),
        ProviderPreset(
            "mimo",
            "Xiaomi MiMo",
            init_provider="openai",
            api_key_env="MIMO_API_KEY",
            extra="openai",
            # Token Plan subscribers: the base URL shown on the Token Plan page.
            base_url="https://api.xiaomimimo.com/v1",
        ),
        ProviderPreset(
            "venice",
            "Venice",
            init_provider="openai",
            api_key_env="VENICE_API_KEY",
            extra="openai",
            base_url="https://api.venice.ai/api/v1",
        ),
        # Providers with their own LangChain integration (default endpoint built in).
        ProviderPreset(
            "deepseek",
            "DeepSeek",
            init_provider="deepseek",
            api_key_env="DEEPSEEK_API_KEY",
            extra="deepseek",
        ),
        ProviderPreset(
            "mistralai",
            "Mistral",
            init_provider="mistralai",
            api_key_env="MISTRAL_API_KEY",
            extra="mistral",
        ),
        ProviderPreset(
            "openrouter",
            "OpenRouter",
            init_provider="openrouter",
            api_key_env="OPENROUTER_API_KEY",
            extra="openrouter",
            # Route only to endpoints that support every parameter sent (tools,
            # tool_choice, response_format). Without it a router model such as
            # openrouter/free may pick a model that ignores tools (seen live).
            options={"openrouter_provider": {"require_parameters": True}},
        ),
        # Meta Model API (api.meta.ai), which replaced the Llama API in 2026.
        ProviderPreset(
            "meta", "Meta", init_provider="meta", api_key_env="MODEL_API_KEY", extra="meta"
        ),
    )
}

ALIASES = {"dashscope": "alibaba", "glm": "zai", "xiaomi": "mimo", "mistral": "mistralai"}


def find_preset(name: str | None) -> ProviderPreset | None:
    if not name:
        return None
    return PRESETS.get(ALIASES.get(name, name))


def split_model(model: str) -> tuple[str | None, str]:
    """'alibaba:qwen-plus' → ('alibaba', 'qwen-plus'); 'ollama:qwen3:8b' keeps its tag."""
    prefix, sep, rest = model.partition(":")
    return (prefix, rest) if sep else (None, model)
