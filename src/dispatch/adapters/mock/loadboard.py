from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, ClassVar

from dispatch.adapters.mock._base import CallRecorder
from dispatch.domain import LoadPosting
from dispatch.ports.base import Capability, NotFoundError, Port
from dispatch.ports.loadboard import LoadMatch, PostingRequest, SearchCriteria, TruckMatch
from dispatch.registry import register


@register(Port.LOADBOARD, "mock")
class MockLoadBoard(CallRecorder):
    provider: ClassVar[str] = "mock"
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.POST_LOAD,
            Capability.UPDATE_POSTING,
            Capability.REMOVE_POSTING,
            Capability.SEARCH_LOADS,
            Capability.SEARCH_TRUCKS,
        }
    )

    def __init__(self, board_name: str = "mockboard", **options: Any) -> None:
        super().__init__(**options)
        self.board_name = board_name
        self.postings: dict[str, LoadPosting] = {}

    async def post_load(self, request: PostingRequest) -> LoadPosting:
        self._record("post_load", request=request.model_dump(mode="json"))
        posting = LoadPosting(
            load_id=request.load_id,
            board=self.board_name,
            posting_id=f"{self.board_name}-{len(self.postings) + 1:05d}",
            rate=request.rate,
        )
        self.postings[posting.posting_id] = posting
        return posting

    async def update_posting(self, posting_id: str, rate: Decimal) -> LoadPosting:
        self._record("update_posting", posting_id=posting_id, rate=str(rate))
        posting = self.postings.get(posting_id)
        if posting is None or posting.status != "active":
            raise NotFoundError(f"posting {posting_id} is not live on {self.board_name}")
        self.postings[posting_id] = posting.model_copy(update={"rate": rate})
        return self.postings[posting_id]

    async def remove_posting(self, posting_id: str) -> None:
        self._record("remove_posting", posting_id=posting_id)
        if posting_id not in self.postings or self.postings[posting_id].status != "active":
            raise NotFoundError(f"posting {posting_id} is not live on {self.board_name}")
        self.postings[posting_id] = self.postings[posting_id].model_copy(
            update={"status": "removed"}
        )

    async def search_loads(self, criteria: SearchCriteria) -> list[LoadMatch]:
        self._record("search_loads", criteria=criteria.model_dump(mode="json"))
        origin = f"{criteria.origin_city or 'Springfield'}, {criteria.origin_state}"
        dests = criteria.destination_states or ["TX", "GA", "OH"]
        return [
            LoadMatch(
                board=self.board_name,
                external_id=f"{self.board_name}-L{i}",
                origin=origin,
                destination=f"Metro City, {state}",
                pickup_date=criteria.pickup_date,
                equipment=criteria.equipment,
                rate=Decimal(1400 + 250 * i),
                miles=500 + 120 * i,
                broker_name=f"Mock Broker {i}",
                broker_mc=f"MC{900100 + i}",
            )
            for i, state in enumerate(dests, start=1)
        ]

    async def search_trucks(self, criteria: SearchCriteria) -> list[TruckMatch]:
        self._record("search_trucks", criteria=criteria.model_dump(mode="json"))
        return [
            TruckMatch(
                board=self.board_name,
                external_id=f"{self.board_name}-T{i}",
                carrier_name=f"Mock Carrier {i}",
                mc_number=f"MC{700100 + i}",
                origin=f"{criteria.origin_city or 'Springfield'}, {criteria.origin_state}",
                equipment=criteria.equipment,
                available_date=criteria.pickup_date or date.today(),
            )
            for i in (1, 2)
        ]
