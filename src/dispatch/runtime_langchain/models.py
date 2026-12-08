"""Chat models for the langchain runtime: whatever the tenant configures.

Provider presets (runtime_langchain/providers.py) need only a model and a key in .env:

    alibaba:qwen-plus                    Alibaba Cloud Model Studio, DASHSCOPE_API_KEY
    zai:glm-5.1                          Z.ai GLM, ZAI_API_KEY
    mimo:mimo-v2.5-pro                   Xiaomi MiMo, MIMO_API_KEY
    venice:<model>                       Venice, VENICE_API_KEY
    deepseek:deepseek-chat               DeepSeek, DEEPSEEK_API_KEY
    mistralai:mistral-large-latest       Mistral, MISTRAL_API_KEY
    openrouter:<vendor>/<model>          OpenRouter, OPENROUTER_API_KEY
    meta:<model>                         Meta Model API, MODEL_API_KEY

Anything else goes straight to `init_chat_model`:

    ollama:qwen3:8b                      local, Ollama (langchain-ollama)
    openai:<model> + base_url            vLLM, LM Studio, llama.cpp, any OpenAI-compatible server
    openai:gpt-5, google_genai:gemini-3-pro, groq:..., bedrock_converse:...

No provider-specific code lives here; for Claude with its full feature set use the
`anthropic` runtime instead.
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from dispatch.config import LangChainModelConfig
from dispatch.runtime_langchain.providers import find_preset, split_model

EXTRAS_HINT = (
    "install the provider package, e.g. `uv sync --extra ollama` "
    "(extras: ollama, openai, deepseek, mistral, openrouter, meta, anthropic, google, groq)"
)


def build_chat_model(cfg: LangChainModelConfig) -> BaseChatModel:
    if not cfg.model:
        raise ValueError(
            "no model configured for the langchain runtime: set langchain.agents.default.model, "
            "e.g. 'alibaba:qwen-plus', 'ollama:qwen3:8b' or 'openai:gpt-5'"
        )
    prefix, _ = split_model(cfg.model)
    preset = find_preset(prefix or cfg.provider)
    cfg = cfg.resolved()
    name = cfg.model
    assert name  # resolving keeps a model id
    kwargs = dict(cfg.options)
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    if (key := cfg.api_key()) is not None:
        kwargs["api_key"] = key
    try:
        model: BaseChatModel = init_chat_model(name, model_provider=cfg.provider, **kwargs)
    except ImportError as exc:
        hint = f"install it with `uv sync --extra {preset.extra}`" if preset else EXTRAS_HINT
        raise ImportError(f"{exc}\n{hint}") from exc
    return model
