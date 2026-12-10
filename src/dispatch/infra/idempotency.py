"""The outbox for external actions: each one runs at most once.

An action (an email, a posting, a booking) is recorded as started before it runs and
as done, with its result, after. When the same action comes up again (a resumed or
retried run reaches the same tool call, a node repeats a step), the outcome depends
on what was recorded:

- done: the recorded result is returned and nothing runs again;
- started but never done: the process stopped in the middle, so the action may or
  may not have happened. It is "in doubt": never repeated silently, a person checks;
- nothing: it runs.

Keys: `thread_id:tool_call_id` for an agent's tool calls, `tenant:load:<id>:<action>`
for actions a step takes by itself (`Outbox.key`).

`get`/`put` remain for plain "send once" marks (notification cards, notices).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from dispatch.infra.audit import AuditSink, MemoryAuditLog

ClaimState = Literal["new", "done", "in_doubt"]


@dataclass(frozen=True)
class Claim:
    state: ClaimState
    result: str | None = None


class InDoubtError(RuntimeError):
    """An external action started before and never finished: it may have happened."""

    def __init__(self, action: str) -> None:
        super().__init__(
            f"'{action}' started earlier and the system stopped before it finished, so it "
            "may already have happened. It was not repeated: a dispatcher has to check it."
        )
        self.action = action


class IdempotencyStore(Protocol):
    def get(self, key: str) -> str | None: ...

    def put(self, key: str, result: str) -> None: ...

    def begin(self, key: str, *, action: str, load_id: str | None = None) -> Claim:
        """Claim an action: `new` means run it now and call `finish`."""
        ...

    def finish(self, key: str, result: str) -> None: ...


class MemoryIdempotencyStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self.outbox: dict[str, tuple[str, str | None]] = {}  # key → (status, result)

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, result: str) -> None:
        self._data[key] = result

    def begin(self, key: str, *, action: str, load_id: str | None = None) -> Claim:
        entry = self.outbox.get(key)
        if entry is None:
            self.outbox[key] = ("pending", None)
            return Claim("new")
        status, result = entry
        if status == "done":
            return Claim("done", result)
        self.outbox[key] = ("in_doubt", None)
        return Claim("in_doubt")

    def finish(self, key: str, result: str) -> None:
        self.outbox[key] = ("done", result)


class Outbox:
    """Runs a step's own external actions once (agents' tool calls use the store
    directly, keyed by tool call)."""

    def __init__(
        self,
        store: IdempotencyStore | None = None,
        audit: AuditSink | None = None,
        tenant_id: str = "",
    ) -> None:
        self.store = store or MemoryIdempotencyStore()
        self.audit = audit or MemoryAuditLog()
        self.tenant_id = tenant_id

    def key(self, load_id: str, action: str) -> str:
        return f"{self.tenant_id}:load:{load_id}:{action}"

    async def once(
        self,
        key: str,
        action: str,
        run: Callable[[], Awaitable[str]],
        *,
        load_id: str | None = None,
    ) -> str:
        """The result of `run()`, executed at most once for `key`. Raises
        `InDoubtError` when an earlier attempt started and never finished."""
        claim = self.store.begin(key, action=action, load_id=load_id)
        if claim.state == "done":
            self.audit.record("action.replayed", action=action, key=key, load_id=load_id)
            return claim.result or ""
        if claim.state == "in_doubt":
            self.audit.record("action.in_doubt", action=action, key=key, load_id=load_id)
            raise InDoubtError(action)
        result = await run()
        self.store.finish(key, result)
        self.audit.record("action.executed", action=action, key=key, load_id=load_id)
        return result
