"""Tenant configuration: providers, policies, agent runtimes and their models.

Flows always run on LangGraph (state, checkpoints, approval pauses). Each agent
inside a flow runs on one of two runtimes:

- `langchain`: `create_agent` with any chat model LangChain can load, including
  local ones (Ollama, vLLM, LM Studio, llama.cpp via an OpenAI-compatible API);
- `anthropic`: Claude through the Anthropic SDK directly, no LangChain model layer.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dispatch.domain.pricing import PricingSettings
from dispatch.policies import PolicySet
from dispatch.ports.base import Port
from dispatch.runtime_langchain.providers import find_preset, split_model

AgentRuntime = Literal["langchain", "anthropic"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
AGENTS = ("intake", "extraction", "offer_intake", "shipper_desk", "loadboard", "negotiation")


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
    # Whether the model takes images (screenshots, scanned pages) as input. When it does
    # not, images are run through local OCR first (see `ocr`).
    reads_images: bool = False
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


class DispatcherConfig(BaseModel):
    """A person who gets load cards and answers approvals."""

    model_config = ConfigDict(extra="forbid")

    name: str
    telegram_id: int | None = Field(
        default=None, description="Telegram user id: their private chat and who may press buttons"
    )
    active: bool = True  # inactive dispatchers keep their history but get no new loads


class OcrSettings(BaseModel):
    """Local OCR for images when the agent's model reads only text."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["rapidocr", "tesseract", "off"] = "rapidocr"
    languages: list[str] = Field(
        default_factory=lambda: ["eng"], description="Tesseract language codes"
    )


class InboxSettings(BaseModel):
    """Which emails the worker reads. By default the whole inbox: senders never label
    their mail, and the mailbox is the dispatchers' working one."""

    model_config = ConfigDict(extra="forbid")

    label: str | None = Field(
        default=None,
        description="Only mail with this label (Gmail) or in this folder (IMAP); "
        "default: the whole inbox",
    )
    # new:    only mail that arrives after the worker first started; older mail is left
    #         to people (no cards for tenders someone already answered)
    # recent: also the last `recent_days`, and every `check_minutes` a check of that
    #         window: emails never processed, runs stopped by an error and approval cards
    #         that never reached Telegram are picked up again
    scan: Literal["new", "recent"] = "new"
    recent_days: int = Field(default=7, ge=1, le=60)
    check_minutes: float = Field(default=60, gt=0)


class DeadlineSettings(BaseModel):
    """Tender response deadlines (`response_required_by`). The worker reminds the
    load's dispatcher once before an undecided tender is due, and says once when it is
    past due. It never declines a tender by itself."""

    model_config = ConfigDict(extra="forbid")

    remind_before_minutes: float = Field(default=60, gt=0)
    check_seconds: float = Field(
        default=60, gt=0, description="How often the worker checks deadlines and postings"
    )


class NegotiationSettings(BaseModel):
    """Carriers' offers. Code decides the next step (dispatch/negotiation.py: book,
    counter once, or wait); counters and bookings go through the policies and
    approvals either way.

    `rules`: the step is carried out without a model. `agent`: the negotiation agent
    gets it on its model and runtime (room for reading carriers' conditions later); a
    step it leaves undone is reported to the load's dispatcher."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["rules", "agent"] = "rules"


DISPATCHERS_ENV = "DISPATCHERS"


def dispatchers_from_env(value: str | None) -> list[DispatcherConfig]:
    """`Anna:111111111, Boris:222222222` → dispatchers with their Telegram ids."""
    people = []
    for item in (value or "").split(","):
        if not item.strip():
            continue
        name, sep, user_id = item.rpartition(":")
        if not sep or not name.strip() or not user_id.strip().lstrip("-").isdigit():
            raise ValueError(f"{DISPATCHERS_ENV}: expected Name:telegram_id, got {item.strip()!r}")
        people.append(DispatcherConfig(name=name.strip(), telegram_id=int(user_id)))
    return people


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
    ocr: OcrSettings = Field(default_factory=OcrSettings)
    inbox: InboxSettings = Field(default_factory=InboxSettings)
    pricing: PricingSettings = Field(default_factory=PricingSettings)
    deadlines: DeadlineSettings = Field(default_factory=DeadlineSettings)
    negotiation: NegotiationSettings = Field(default_factory=NegotiationSettings)
    # New loads are assigned round-robin among the active dispatchers. Who they are
    # (names and Telegram ids) is the deployment's data: it comes from .env
    # (DISPATCHERS), never from the YAML; see from_yaml.
    dispatchers: list[DispatcherConfig] = Field(default_factory=list)

    @property
    def active_dispatchers(self) -> list[DispatcherConfig]:
        return [d for d in self.dispatchers if d.active]

    def dispatcher(self, name: str | None) -> DispatcherConfig | None:
        return next((d for d in self.dispatchers if d.name == name), None)

    def dispatcher_by_telegram(self, user_id: int) -> DispatcherConfig | None:
        return next((d for d in self.dispatchers if d.telegram_id == user_id), None)

    @model_validator(mode="after")
    def _validate(self) -> TenantConfig:
        names = [d.name for d in self.dispatchers]
        if len(set(names)) != len(names):
            raise ValueError(f"dispatcher names must be unique: {names}")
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
    def from_yaml(cls, path: str | Path, environ: Mapping[str, str] | None = None) -> TenantConfig:
        """The YAML holds settings; people, ids and credentials come from the
        environment (.env), so a config file can be shared without them."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "dispatchers" in data:
            raise ValueError(
                f"{path}: dispatchers go to .env, not the config: "
                f"{DISPATCHERS_ENV}=Anna:111111111,Boris:222222222"
            )
        env = os.environ if environ is None else environ
        data["dispatchers"] = dispatchers_from_env(env.get(DISPATCHERS_ENV))
        return cls.model_validate(data)
