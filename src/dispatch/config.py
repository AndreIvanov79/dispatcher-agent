"""Tenant configuration: providers, policies, agent runtimes and their models.

Flows always run on LangGraph (state, checkpoints, approval pauses). Each agent
inside a flow runs on one of two runtimes:

- `langchain`: `create_agent` with any chat model LangChain can load, including
  local ones (Ollama, vLLM, LM Studio, llama.cpp via an OpenAI-compatible API);
- `anthropic`: Claude through the Anthropic SDK directly, no LangChain model layer.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dispatch.policies import PolicySet
from dispatch.ports.base import Port
from dispatch.runtime_langchain.providers import find_preset, split_model

AgentRuntime = Literal["langchain", "anthropic"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
AGENTS = ("extraction", "shipper_desk", "loadboard")


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    options: dict[str, Any] = Field(default_factory=dict)


class CompanyProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    contact: str = Field(description="Contact line used on load board postings")
    email: str | None = None
    mc_number: str | None = None


# --- LangChain runtime ---------------------------------------------------------------


class LangChainModelConfig(BaseModel):
    """One agent's model for the LangChain runtime (loaded with `init_chat_model`)."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        default=None,
        description="'provider:model': a preset ('alibaba:qwen-plus', 'deepseek:deepseek-chat', "
        "'zai:glm-5.1', ...; see runtime_langchain/providers.py) or any init_chat_model "
        "provider ('ollama:qwen3:8b', 'openai:gpt-5', 'google_genai:gemini-3-pro')",
    )
    provider: str | None = Field(default=None, description="Provider when `model` has no prefix")
    base_url: str | None = Field(
        default=None, description="Local or self-hosted endpoint, e.g. http://localhost:11434"
    )
    api_key_env: str | None = Field(
        default=None, description="Name of the environment variable holding the API key"
    )
    # How structured output is requested: `auto` lets LangChain pick native JSON schema
    # when the model profile supports it, otherwise a tool call. Local models differ,
    # so it can be forced either way.
    structured_output: Literal["auto", "provider", "tool"] = "auto"
    options: dict[str, Any] = Field(
        default_factory=dict, description="Extra init_chat_model kwargs: temperature, timeout..."
    )

    def resolved(self) -> LangChainModelConfig:
        """Apply a provider preset: endpoint, key variable and structured output defaults.

        Explicit settings win. Idempotent; configs without a preset come back unchanged.
        """
        if not self.model:
            return self
        prefix, name = split_model(self.model)
        preset = find_preset(prefix) if prefix else find_preset(self.provider)
        if preset is None:
            return self
        return self.model_copy(
            update={
                "model": name,
                "provider": preset.init_provider,
                "base_url": self.base_url or preset.base_url,
                "api_key_env": self.api_key_env or preset.api_key_env,
                "structured_output": (
                    self.structured_output
                    if self.structured_output != "auto"
                    else preset.structured_output
                ),
                "options": {**preset.options, **self.options},
            }
        )

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ValueError(
                f"environment variable {self.api_key_env} is not set "
                f"(put the key for {self.model} in .env)"
            )
        return key


class LangChainSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agents: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def model_for(self, agent: str) -> LangChainModelConfig:
        merged = {**self.agents.get("default", {}), **self.agents.get(agent, {})}
        return LangChainModelConfig(**merged).resolved()


# --- Anthropic runtime ---------------------------------------------------------------


class ClaudeModelConfig(BaseModel):
    """One agent's Claude settings for the Anthropic runtime."""

    model_config = ConfigDict(extra="forbid")

    model: str = "claude-opus-5-5"
    # Thinking is adaptive; effort is the control for depth, latency and cost.
    # Claude Opus 5.5 defaults to "medium" when omitted; we always send it.
    effort: Effort = "medium"
    max_tokens: int = Field(default=16_000, description="Covers thinking and the reply")
    # Server-side retry on Anthropic's recommended model when safety classifiers decline.
    refusal_fallback: bool = True
    thinking_display: Literal["omitted", "summarized"] | None = None
    prompt_cache: bool = True


class AnthropicSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | None = Field(default=None, description="API base URL, e.g. a proxy")
    # What the API does with a replayed thinking block whose conversation prefix changed.
    # The runtime only appends to a conversation, so this guards against bugs and config
    # edits between a pause and a resume (e.g. a renamed company in the system prompt).
    thinking_prefix_mismatch: Literal["drop_block", "error"] = "drop_block"
    agents: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def model_for(self, agent: str) -> ClaudeModelConfig:
        merged = {**self.agents.get("default", {}), **self.agents.get(agent, {})}
        return ClaudeModelConfig(**merged)


# --- Tenant ---------------------------------------------------------------------------


class TenantConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    company: CompanyProfile
    storage: ProviderConfig = Field(default_factory=lambda: ProviderConfig(provider="memory"))
    providers: dict[Port, list[ProviderConfig]] = Field(default_factory=dict)
    policies: PolicySet = Field(default_factory=PolicySet)
    agent_runtime: AgentRuntime = "langchain"
    # Per-agent exceptions, e.g. {extraction: langchain} with a local model for the
    # email text and Claude for the decisions.
    agent_runtime_overrides: dict[str, AgentRuntime] = Field(default_factory=dict)
    langchain: LangChainSettings = Field(default_factory=LangChainSettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)

    @model_validator(mode="after")
    def _validate(self) -> TenantConfig:
        if Port.STORAGE in self.providers:
            raise ValueError("configure the primary database under `storage`, not `providers`")
        for agent in {*AGENTS, *self.langchain.agents, *self.anthropic.agents}:
            self.langchain.model_for(agent)  # fail fast on bad agent settings
            self.anthropic.model_for(agent)
        unknown = set(self.agent_runtime_overrides) - set(AGENTS)
        if unknown:
            raise ValueError(f"agent_runtime_overrides: unknown agents {sorted(unknown)}")
        return self

    def runtime_for(self, agent: str) -> AgentRuntime:
        return self.agent_runtime_overrides.get(agent, self.agent_runtime)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TenantConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
