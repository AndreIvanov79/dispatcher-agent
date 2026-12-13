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

from dispatch.domain.models import EquipmentType
from dispatch.domain.pricing import PricingSettings
from dispatch.policies import PolicySet
from dispatch.ports.base import Port
from dispatch.runtime_langchain.providers import find_preset, split_model

AgentRuntime = Literal["langchain", "anthropic"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
AGENTS = (
    "intake",
    "extraction",
    "offer_intake",
    "shipper_desk",
    "loadboard",
    "negotiation",
    "truck_dispatch",
)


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


# --- the fleet (direction carrier): our clients' trucks ---------------------------------

FleetSourceName = Literal["config", "storage"]
DriverMessages = Literal["driver", "dispatcher"]


class FleetCarrierConfig(BaseModel):
    """A client carrier whose trucks we dispatch. Its name comes from .env (CARRIERS):
    an owner-operator's company is often a person's name."""

    model_config = ConfigDict(extra="forbid")

    mc: str = Field(pattern=r"^\d{1,8}$", description="MC number, digits only")
    dot: str | None = Field(default=None, pattern=r"^\d{1,8}$")


class FleetTruckConfig(BaseModel):
    """A truck we dispatch: no people in it (the driver comes from .env, DRIVERS)."""

    model_config = ConfigDict(extra="forbid")

    unit: str = Field(min_length=1, description="unit number, as dispatchers call the truck")
    carrier_mc: str = Field(pattern=r"^\d{1,8}$", description="the client carrier it runs for")
    equipment: EquipmentType
    length_ft: int | None = Field(default=None, ge=1, le=60)
    home: str | None = Field(default=None, description='home base, "City, ST"')
    eld_vehicle_id: str | None = None
    eld_driver_id: str | None = None
    max_deadhead_miles: int | None = Field(default=None, ge=0)
    min_rpm: float | None = Field(default=None, ge=0, description="lowest $/loaded mile")
    avoid_states: list[str] = Field(default_factory=list)


class FleetSettings(BaseModel):
    """Where the trucks come from: `config` (below, with people from .env) or `storage`
    (the main database). The switch is DISPATCH_FLEET_SOURCE in .env."""

    model_config = ConfigDict(extra="forbid")

    source: FleetSourceName = "config"
    carriers: list[FleetCarrierConfig] = Field(default_factory=list)
    trucks: list[FleetTruckConfig] = Field(default_factory=list)
    # From .env, never from the YAML (see from_yaml): MC → the client's name, and
    # the drivers (name, Telegram id, unit).
    carrier_names: dict[str, str] = Field(default_factory=dict)
    drivers: list[DriverConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate(self) -> FleetSettings:
        mcs = [c.mc for c in self.carriers]
        if len(set(mcs)) != len(mcs):
            raise ValueError(f"fleet.carriers: MC numbers must be unique: {mcs}")
        units = [t.unit.casefold() for t in self.trucks]
        if len(set(units)) != len(units):
            raise ValueError(f"fleet.trucks: unit numbers must be unique: {units}")
        unknown = sorted({t.carrier_mc for t in self.trucks} - set(mcs))
        if unknown:
            raise ValueError(f"fleet.trucks: carrier_mc not in fleet.carriers: {unknown}")
        driven = {t.unit.casefold() for t in self.trucks}
        strays = sorted(d.unit for d in self.drivers if d.unit.casefold() not in driven)
        if strays and self.trucks:
            raise ValueError(f"{DRIVERS_ENV}: no truck with unit {strays} in fleet.trucks")
        return self


class TruckDispatchSettings(BaseModel):
    """Finding loads for a free truck. Thresholds are placeholders: the dispatch service
    sets its own. `driver_messages` comes from .env (DISPATCH_DRIVER_MESSAGES)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["rules", "agent"] = "rules"
    driver_messages: DriverMessages = "dispatcher"
    show_rate: bool = False  # does the driver see the rate in the instructions
    max_deadhead_miles: int = Field(default=150, ge=0)
    min_rpm: float = Field(default=2.0, ge=0, description="lowest $/loaded mile")
    shortlist_size: int = Field(default=5, ge=1, le=10)
    free_for_hours: int = Field(default=48, ge=1, description="a /free mark expires after")
    pickup_window_days: int = Field(default=1, ge=0, description="pickups up to N days later")
    max_weight_lbs: int = Field(default=45000, ge=0)
    # Points: all-in $/mile in cents, plus these.
    reload_points: float = Field(default=4, ge=0, description="per load out of the delivery city")
    reload_points_max: float = Field(default=20, ge=0)
    market_points: float = Field(default=1, ge=0, description="per % over market (or under)")
    # The bid: the posted rate, raised to the market rate by at most this share.
    bid_over_posted_max: float = Field(default=0.10, ge=0, le=1)
    road_miles: bool = Field(
        default=False,
        description="empty miles of the picks by road (providers.mileage), not estimated",
    )


class DriverConfig(BaseModel):
    """A driver, from .env (DRIVERS): who drives which unit, and their Telegram id."""

    model_config = ConfigDict(extra="forbid")

    name: str
    telegram_id: int | None = None
    unit: str


DISPATCHERS_ENV = "DISPATCHERS"
DRIVERS_ENV = "DRIVERS"
CARRIERS_ENV = "CARRIERS"
FLEET_SOURCE_ENV = "DISPATCH_FLEET_SOURCE"
DRIVER_MESSAGES_ENV = "DISPATCH_DRIVER_MESSAGES"


def _items(value: str | None) -> list[str]:
    """Items of an .env list: `;` between them if a name has a comma, else `,`."""
    text = value or ""
    return [i.strip() for i in text.split(";" if ";" in text else ",") if i.strip()]


def drivers_from_env(value: str | None) -> list[DriverConfig]:
    """`Mike:111111111:101, Lena:222222222:102` → drivers, their Telegram ids, units.
    The id may be left empty (`Mike::101`) until the driver has written to the bot."""
    drivers = []
    for item in _items(value):
        parts = [p.strip() for p in item.split(":")]
        if (
            len(parts) != 3
            or not parts[0]
            or not parts[2]
            or not (parts[1] == "" or parts[1].isdigit())
        ):
            raise ValueError(f"{DRIVERS_ENV}: expected Name:telegram_id:unit, got {item!r}")
        name, user_id, unit = parts
        telegram = int(user_id) if user_id else None
        drivers.append(DriverConfig(name=name, telegram_id=telegram, unit=unit))
    return drivers


def carriers_from_env(value: str | None) -> dict[str, str]:
    """`123456:Swift Haul LLC; 223344:Jane Doe Trucking` → MC → name."""
    names = {}
    for item in _items(value):
        mc, sep, name = item.partition(":")
        if not sep or not mc.strip().isdigit() or not name.strip():
            raise ValueError(f"{CARRIERS_ENV}: expected MC:Name, got {item!r}")
        names[mc.strip()] = name.strip()
    return names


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
    fleet: FleetSettings = Field(default_factory=FleetSettings)
    truck_dispatch: TruckDispatchSettings = Field(default_factory=TruckDispatchSettings)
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
        fleet = dict(data.get("fleet") or {})
        for kind in ("carriers", "trucks"):
            for entry in fleet.get(kind) or []:
                if isinstance(entry, dict) and {"name", "email", "phone", "driver"} & set(entry):
                    raise ValueError(
                        f"{path}: fleet.{kind}: names and contacts go to .env, not the "
                        f"config: {CARRIERS_ENV}=123456:Name, {DRIVERS_ENV}=Name:telegram_id:unit"
                    )
        for key in ("carrier_names", "drivers", "source"):
            if key in fleet:
                raise ValueError(f"{path}: fleet.{key} comes from .env, not the config")
        fleet["carrier_names"] = carriers_from_env(env.get(CARRIERS_ENV))
        fleet["drivers"] = drivers_from_env(env.get(DRIVERS_ENV))
        if source := env.get(FLEET_SOURCE_ENV):
            fleet["source"] = source.strip()
        data["fleet"] = fleet
        if messages := env.get(DRIVER_MESSAGES_ENV):
            truck_dispatch = dict(data.get("truck_dispatch") or {})
            if "driver_messages" in truck_dispatch:
                raise ValueError(
                    f"{path}: truck_dispatch.driver_messages comes from .env "
                    f"({DRIVER_MESSAGES_ENV})"
                )
            truck_dispatch["driver_messages"] = messages.strip()
            data["truck_dispatch"] = truck_dispatch
        return cls.model_validate(data)
