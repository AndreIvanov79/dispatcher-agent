"""Framework-neutral tools.

A tool is a typed async function over ports plus metadata. Both agent runtimes
use the same tools: the langchain runtime wraps them as LangChain tools, the
anthropic runtime sends their JSON schema to the Messages API and runs them itself.

Argument descriptions live in the signature (`Annotated[str, Field(description=...)]`),
the tool description in the docstring.

A tool may compute fields for its approval policy (`policy_args`): facts the model
must not supply, such as the vetting verdict of the carrier being booked. Policies
see the call's arguments plus these fields (`policy_view`).
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from dispatch.domain import InvalidTransitionError
from dispatch.infra.idempotency import InDoubtError
from dispatch.ports.base import Capability, PortError

ToolFn = Callable[..., Awaitable[str]]
PolicyArgsFn = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


class ToolError(Exception):
    """An expected failure the model should see and react to (bad input, wrong state)."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: ToolFn
    capability: Capability
    external: bool  # side effects outside our system → governed by approval policies
    policy_args: PolicyArgsFn | None = None

    def input_schema(self) -> dict[str, Any]:
        """The arguments' JSON schema, nested models written out in place (no `$ref`)."""
        schema = self.args_model.model_json_schema()
        defs = schema.pop("$defs", {})
        inlined: dict[str, Any] = _inline(schema, defs)
        return inlined

    def validate(self, args: Mapping[str, Any]) -> BaseModel:
        try:
            return self.args_model.model_validate(dict(args))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ToolError(f"invalid arguments for {self.name}: {problems}") from exc

    async def run(self, args: Mapping[str, Any]) -> str:
        parsed = self.validate(args)
        kwargs = {name: getattr(parsed, name) for name in type(parsed).model_fields}
        try:
            return await self.fn(**kwargs)
        except InDoubtError as exc:
            raise ToolError(f"{exc} Do not retry it; tell the dispatcher.") from exc
        except (PortError, InvalidTransitionError, ValueError) as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc


def _inline(node: Any, defs: Mapping[str, Any]) -> Any:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            rest = {k: v for k, v in node.items() if k != "$ref"}
            return {**_inline(defs[ref.removeprefix("#/$defs/")], defs), **rest}
        return {k: _inline(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline(v, defs) for v in node]
    return node


async def policy_view(tool: Tool, args: Mapping[str, Any]) -> dict[str, Any]:
    """What the policy sees: the arguments plus the fields the tool computes."""
    if tool.policy_args is None:
        return dict(args)
    return {**args, **await tool.policy_args(args)}


def args_model_for(fn: ToolFn, name: str) -> type[BaseModel]:
    """Pydantic model of a function's parameters (extra arguments are rejected)."""
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}
    for param in inspect.signature(fn).parameters.values():
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param.name] = (hints[param.name], default)
    model_name = "".join(part.title() for part in name.split("_")) + "Args"
    model: type[BaseModel] = create_model(
        model_name, __config__=ConfigDict(extra="forbid"), **fields
    )
    return model


def make_tool(
    fn: ToolFn,
    *,
    capability: Capability,
    external: bool,
    policy_args: PolicyArgsFn | None = None,
) -> Tool:
    name = fn.__name__
    return Tool(
        name=name,
        description=inspect.cleandoc(fn.__doc__ or ""),
        args_model=args_model_for(fn, name),
        fn=fn,
        capability=capability,
        external=external,
        policy_args=policy_args,
    )
