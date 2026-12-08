from __future__ import annotations

from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.ports.base import Capability, NotFoundError, Port
from dispatch.ports.tracking import TrackingStatus
from dispatch.registry import register


@register(Port.TRACKING, "mock")
class MockTracking(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.TRACK_LOAD})

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.sessions: dict[str, TrackingStatus] = {}

    async def start_tracking(self, load_id: str, driver_phone: str) -> str:
        self._record("start_tracking", load_id=load_id, driver_phone=driver_phone)
        tracking_id = f"trk-{load_id}"
        self.sessions[tracking_id] = TrackingStatus(
            provider=self.provider, tracking_id=tracking_id, state="pending"
        )
        return tracking_id

    async def get_status(self, tracking_id: str) -> TrackingStatus:
        self._record("get_status", tracking_id=tracking_id)
        if tracking_id not in self.sessions:
            raise NotFoundError(tracking_id)
        return self.sessions[tracking_id]
