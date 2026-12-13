"""Provider registry: tenant config → adapter instances.

Adapters register themselves with `@register(port, provider)`. Real providers
live in `dispatch.adapters.<port>.<provider>` and are imported lazily, so a
tenant only needs the dependencies of the providers it actually uses.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from dispatch.fleet import fleet_source
from dispatch.ports.base import Capability, CapabilityNotSupportedError, Port

if TYPE_CHECKING:
    from dispatch.config import ProviderConfig, TenantConfig
    from dispatch.ports.fleet import FleetSource
    from dispatch.ports.storage import LoadRepository

T = TypeVar("T")

_FACTORIES: dict[tuple[Port, str], Callable[..., Any]] = {}


def register(port: Port, provider: str) -> Callable[[type[T]], type[T]]:
    def decorator(cls: type[T]) -> type[T]:
        key = (port, provider)
        if key in _FACTORIES and _FACTORIES[key] is not cls:
            raise ValueError(f"provider {provider!r} already registered for {port}")
        _FACTORIES[key] = cls
        return cls

    return decorator


def _ensure_loaded(port: Port, provider: str) -> None:
    if (port, provider) in _FACTORIES:
        return
    importlib.import_module("dispatch.adapters.mock")
    if (port, provider) in _FACTORIES:
        return
    module = f"dispatch.adapters.{port.value}.{provider}"
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if not (exc.name and module.startswith(exc.name)):
            raise  # the adapter exists but one of its dependencies is missing
    if (port, provider) not in _FACTORIES:
        known = sorted(name for (p, name) in _FACTORIES if p is port)
        raise ValueError(f"unknown {port.value} provider {provider!r}; available: {known}")


def available_providers(port: Port) -> list[str]:
    importlib.import_module("dispatch.adapters.mock")
    return sorted(name for (p, name) in _FACTORIES if p is port)


def create_adapter(port: Port, config: ProviderConfig, *, tenant_id: str) -> Any:
    _ensure_loaded(port, config.provider)
    return _FACTORIES[(port, config.provider)](**config.options, tenant_id=tenant_id)


@dataclass
class Providers:
    """The adapters configured for one tenant."""

    tenant_id: str
    storage: LoadRepository
    by_port: dict[Port, list[Any]] = field(default_factory=dict)
    fleet: FleetSource | None = None  # the trucks we dispatch (direction carrier)

    def all(self, port: Port) -> list[Any]:
        return list(self.by_port.get(port, []))

    def with_capability(self, port: Port, capability: Capability) -> list[Any]:
        return [a for a in self.all(port) if capability in a.capabilities]

    def first(self, port: Port, capability: Capability) -> Any:
        adapters = self.with_capability(port, capability)
        if not adapters:
            raise CapabilityNotSupportedError(
                f"no configured {port.value} provider for {capability}"
            )
        return adapters[0]

    def capabilities(self) -> frozenset[Capability]:
        caps: set[Capability] = set(self.storage.capabilities)
        for adapters in self.by_port.values():
            for adapter in adapters:
                caps |= adapter.capabilities
        return frozenset(caps)


def build_providers(config: TenantConfig) -> Providers:
    tenant = config.tenant_id
    storage = create_adapter(Port.STORAGE, config.storage, tenant_id=tenant)
    by_port = {
        port: [create_adapter(port, pc, tenant_id=tenant) for pc in configs]
        for port, configs in config.providers.items()
    }
    fleet = fleet_source(config, storage)
    return Providers(tenant_id=config.tenant_id, storage=storage, by_port=by_port, fleet=fleet)
