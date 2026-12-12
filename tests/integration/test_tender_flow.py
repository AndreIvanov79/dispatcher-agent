"""The tender flow end to end: one LangGraph flow, identical expectations for both
agent runtimes (no network).

langchain runtime: scripted chat models. anthropic runtime: the real AsyncAnthropic
client against a scripted Messages API. Both follow the same scenarios.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from dispatch.config import AgentRuntime, TenantConfig
from dispatch.domain import LoadStatus
from dispatch.flows.base import Decision, RunOutcome
from dispatch.flows.tender_graph import TenderFlow, open_flow
from dispatch.infra.audit import MemoryAuditLog
from dispatch.ports.base import Port
from dispatch.registry import Providers, build_providers
from dispatch.runtime_langchain.scripted import (
    extraction_script,
    offline_model_factory,
    scripted_model,
)
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import fixed_extraction
from tests.conftest import fixture_text, golden, make_config, make_email

RUNTIMES: list[AgentRuntime] = ["langchain", "anthropic"]
APPROVE = Decision(type="approve")


@asynccontextmanager
async def session(
    runtime: AgentRuntime,
    config: TenantConfig,
    *,
    state_url: str = "memory",
    providers: Providers | None = None,
    extraction: dict[str, Any] | None = None,
) -> AsyncIterator[TenderFlow]:
    kwargs: dict[str, Any] = {}
    if extraction is not None:
        if runtime == "langchain":
            fixed = scripted_model(extraction_script(fixed_extraction(extraction)))
            kwargs["model_factory"] = lambda agent: (
                fixed if agent == "extraction" else offline_model_factory(agent)
            )
        else:
            kwargs["anthropic_client"] = FakeAnthropicAPI(
                extractor=fixed_extraction(extraction)
            ).client()
    async with open_flow(
        config, state_url=state_url, runtime=runtime, offline=True, providers=providers, **kwargs
    ) as flow:
        assert set(flow.runtimes.values()) == {runtime}
        yield flow


def tender_email() -> Any:
    return make_email(fixture_text("tender_starred_anon.txt"))


async def approve_all(flow: TenderFlow, outcome: RunOutcome) -> RunOutcome:
    while outcome.status == "paused":
        decisions = {a.id: APPROVE for a in outcome.approvals}
        outcome = await flow.resume(outcome.thread_id, decisions)
    return outcome


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_tender_is_accepted_and_posted_after_two_approvals(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t1", tender_email())
        assert first.status == "paused"
        assert first.values["extraction_source"] == "template:ab_tender"
        assert [a.action for a in first.approvals] == ["accept_tender"]
        load_id = first.values["load_id"]
        assert (await flow.providers.storage.get(load_id)).status is LoadStatus.PRICED

        second = await flow.resume("t1", {first.approvals[0].id: APPROVE})
        assert [a.action for a in second.approvals] == ["post_load"]
        assert second.approvals[0].args["rate"] == 732.0  # market avg < 90% of the $1000 tender
        assert second.approvals[0].allowed_decisions == ["approve", "edit", "reject"]

        final = await flow.resume("t1", {second.approvals[0].id: APPROVE})

    # posted: the load's run now waits for carriers' offers
    assert (final.status, final.waiting_for) == ("waiting", ["offer"])
    assert final.thread_id == f"{config.tenant_id}:load:{load_id}"
    assert final.values["tender_decision"] == "accepted"
    load = await flow.providers.storage.get(load_id)
    assert load.status is LoadStatus.POSTED
    assert [(p.posting_id, p.rate) for p in load.postings] == [("mockboard-00001", 732)]
    mailbox = flow.providers.all(Port.MAIL)[0]
    assert mailbox.outbox[0].to == ["tenders@example-brewing.example"]
    assert "We accept load tender 30100001" in mailbox.outbox[0].body_text


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_dispatcher_edit_changes_the_posted_rate(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t-edit", tender_email())
        second = await flow.resume("t-edit", {first.approvals[0].id: APPROVE})
        request = second.approvals[0]
        edit = Decision(type="edit", args={**request.args, "rate": 700})
        final = await flow.resume("t-edit", {request.id: edit})
    load = await flow.providers.storage.get(final.values["load_id"])
    assert [p.rate for p in load.postings] == [700]
    assert "700" in final.values["posting_summary"]


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_edit_into_denied_range_is_blocked(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t-deny", tender_email())
        second = await flow.resume("t-deny", {first.approvals[0].id: APPROVE})
        request = second.approvals[0]
        edit = Decision(type="edit", args={**request.args, "rate": 20000})  # deny_if rate > 10000
        final = await flow.resume("t-deny", {request.id: edit})
    load = await flow.providers.storage.get(final.values["load_id"])
    assert load.postings == []
    assert load.status is LoadStatus.TENDER_ACCEPTED
    assert "blocked by company policy" in final.values["posting_summary"]


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_rejected_tender_acceptance_stops_the_flow(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t2", tender_email())
        reject = Decision(type="reject", message="customer on credit hold")
        final = await flow.resume("t2", {first.approvals[0].id: reject})
    # nothing was sent; the load waits until a dispatcher asks to decide again
    assert (final.status, final.waiting_for) == ("waiting", ["decide_again"])
    assert final.values["tender_decision"] == "undecided"
    assert "credit hold" in final.values["desk_summary"]
    assert "posting_summary" not in final.values
    load = await flow.providers.storage.get(final.values["load_id"])
    assert load.status is LoadStatus.PRICED


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_duplicate_email_does_not_create_second_load(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("a", tender_email())
        again = await flow.start("b", tender_email())
    assert again.values["load_id"] == first.values["load_id"]
    assert again.values["extraction_source"] == "existing"
    assert again.status == "finished"


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_unknown_format_goes_through_llm_extraction(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    payload = golden("broker_offer_freeform_anon")["expected"]
    email = make_email(fixture_text("broker_offer_freeform_anon.txt"), "<offer-1@example>")
    async with session(runtime, config, extraction=payload) as flow:
        result = await flow.start("llm", email)
        load = await flow.providers.storage.get(result.values["load_id"])
    assert result.values["extraction_source"] == "llm"
    assert load.refs.shipment_id == "NW-55821"
    assert load.direction.value == "carrier"  # a broker's offer is carrier-side work
    assert result.status == "finished"  # the brokered tender flow does not apply


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_bad_resume_requests_change_nothing(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t-bad", tender_email())
        with pytest.raises(ValueError, match="no pending approval"):
            await flow.resume("t-bad", {"nope": APPROVE})
        still = await flow.status("t-bad")
        assert still is not None
        assert [a.id for a in still.approvals] == [first.approvals[0].id]
        final = await approve_all(flow, still)
        assert final.status == "waiting"
        with pytest.raises(ValueError, match="no pending approval"):
            await flow.resume("t-bad", {first.approvals[0].id: APPROVE})


async def _restart_scenario(runtime: AgentRuntime, tmp_path: Path, state_url: str) -> None:
    config = make_config(
        storage={"provider": "sqlite", "options": {"path": str(tmp_path / "loads.db")}}
    )
    thread = f"restart-{uuid.uuid4().hex[:8]}"  # the state store may outlive the test
    # process 1: runs until the first approval, then goes away
    async with session(runtime, config, state_url=state_url) as flow:
        first = await flow.start(thread, tender_email())
        assert [a.action for a in first.approvals] == ["accept_tender"]

    # process 2: fresh objects, same durable state → approve everything
    providers = build_providers(config)
    async with session(runtime, config, state_url=state_url, providers=providers) as flow:
        pending = await flow.status(thread)
        assert pending is not None
        assert [a.action for a in pending.approvals] == ["accept_tender"]
        final = await approve_all(flow, pending)

    load = await providers.storage.get(final.values["load_id"])
    assert load.status is LoadStatus.POSTED
    assert len(load.postings) == 1


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_survives_restart_with_sqlite_state(runtime: AgentRuntime, tmp_path: Path) -> None:
    await _restart_scenario(runtime, tmp_path, f"sqlite:///{tmp_path / 'state.sqlite'}")


@pytest.mark.postgres
@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_survives_restart_with_postgres_state(runtime: AgentRuntime, tmp_path: Path) -> None:
    url = os.environ.get("DISPATCH_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("DISPATCH_TEST_POSTGRES_URL is not set")
    await _restart_scenario(runtime, tmp_path, url)


async def test_runtimes_can_be_mixed_per_agent() -> None:
    """E.g. a local model reads the email, Claude makes the decisions."""
    config = make_config(
        agent_runtime="anthropic",
        agent_runtime_overrides={"extraction": "langchain"},
        negotiation={"mode": "agent"},  # rules (the default) take no model at all
    )
    api = FakeAnthropicAPI()
    async with open_flow(
        config, state_url="memory", offline=True, prefer_llm=True, anthropic_client=api.client()
    ) as flow:
        assert flow.runtimes == {
            "intake": "anthropic",
            "extraction": "langchain",
            "offer_intake": "anthropic",
            "shipper_desk": "anthropic",
            "loadboard": "anthropic",
            "negotiation": "anthropic",
        }
        first = await flow.start("mixed", tender_email())
        outcome = await approve_all(flow, first)  # on the load's thread from here
    assert first.values["extraction_source"] == "llm"
    assert outcome.values["tender_decision"] == "accepted"
    assert api.requests_for("extraction") == []  # extraction ran on the langchain runtime
    assert api.requests_for("shipper_desk") and api.requests_for("loadboard")


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_decide_again_brings_the_tender_back(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t-again", tender_email())
        load_id = first.values["load_id"]
        waiting = await flow.resume("t-again", {first.approvals[0].id: Decision(type="reject")})
        assert waiting.waiting_for == ["decide_again"]
        assert await flow.deliver(load_id, "offer") is None  # not what it waits for

        priced = (await flow.providers.storage.get(load_id)).pricing
        again = await flow.deliver(load_id, "decide_again", {"by": "Dispatcher A"})
        assert again is not None
        repriced = (await flow.providers.storage.get(load_id)).pricing
        assert priced and repriced and repriced.priced_at > priced.priced_at  # priced afresh
        assert [a.action for a in again.approvals] == ["accept_tender"]
        assert again.approvals[0].id != first.approvals[0].id  # a new decision
        final = await approve_all(flow, again)

    assert (final.status, final.waiting_for) == ("waiting", ["offer"])
    assert final.values["last_event"]["kind"] == "decide_again"
    assert (await flow.providers.storage.get(load_id)).status is LoadStatus.POSTED
    assert len(flow.providers.all(Port.MAIL)[0].outbox) == 1  # one answer to the shipper


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_every_external_action_is_audited(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        final = await approve_all(flow, await flow.start("t-audit", tender_email()))
        audit = flow.audit
        assert isinstance(audit, MemoryAuditLog)
        events = [(e.event, e.data.get("tool") or e.data.get("action")) for e in audit.entries]
    load_id = final.values["load_id"]
    for expected in [
        ("approval.decision", "accept_tender"),
        ("tool.executed", "accept_tender"),
        ("action.executed", "tender_reply"),
        ("approval.decision", "post_load"),
        ("tool.executed", "post_load"),
    ]:
        assert expected in events, expected
    replies = [e for e in audit.entries if e.data.get("action") == "tender_reply"]
    assert replies[0].data["load_id"] == load_id


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_reply_cut_off_in_the_middle_is_not_sent_twice(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    providers = build_providers(config)
    mailbox = providers.all(Port.MAIL)[0]
    real_send = mailbox.send
    calls = 0

    async def send_then_die(mail: Any) -> str:
        nonlocal calls
        calls += 1
        await real_send(mail)  # the email left...
        raise RuntimeError("process killed")  # ...and the process died before recording it

    mailbox.send = send_then_die
    async with session(runtime, config, providers=providers) as flow:
        first = await flow.start("t-cut", tender_email())
        with pytest.raises(RuntimeError, match="process killed"):
            await flow.resume("t-cut", {first.approvals[0].id: APPROVE})
        mailbox.send = real_send
        # the next pass continues it (a person may be asked again: approving is safe)
        retried = await approve_all(flow, await flow.process("t-cut", tender_email()))

    assert calls == 1 and len(mailbox.outbox) == 1  # never sent a second time
    assert isinstance(flow.audit, MemoryAuditLog) and flow.audit.events("action.in_doubt")
    assert retried.values["tender_decision"] == "accepted"  # the load did move on
    assert (await providers.storage.get(retried.values["load_id"])).status is LoadStatus.POSTED


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_the_price_check_is_kept_on_the_load(
    runtime: AgentRuntime, config: TenantConfig
) -> None:
    async with session(runtime, config) as flow:
        first = await flow.start("t-price", tender_email())
    load = await flow.providers.storage.get(first.values["load_id"])
    price = load.pricing
    assert price is not None and price.decision == "accept"
    assert price.miles is not None and price.miles.miles == 305
    assert (price.target_buy, price.max_buy, price.margin_pct) == (732, 805, Decimal("26.8"))
    assert load.rates.buy_rate == 732  # the target buy, until a carrier is booked


@pytest.mark.parametrize("runtime", RUNTIMES)
async def test_policies_see_the_price_check(runtime: AgentRuntime) -> None:
    config = make_config(
        policies={
            "default_external": "approve",
            "actions": {
                "accept_tender": {
                    "mode": "approve",
                    "auto_if": [{"arg": "price_decision", "op": "eq", "value": "accept"}],
                },
                "post_load": {
                    "mode": "approve",
                    "deny_if": [{"arg": "rate_to_max_buy", "op": "gt", "value": 1}],
                },
            },
        }
    )
    async with session(runtime, config) as flow:
        first = await flow.start("t-policy", tender_email())
        # accepted without a card: the price check said accept
        assert [a.action for a in first.approvals] == ["post_load"]
        request = first.approvals[0]
        too_much = Decision(type="edit", args={**request.args, "rate": 900})  # max buy 805
        final = await flow.resume("t-policy", {request.id: too_much})
    load = await flow.providers.storage.get(final.values["load_id"])
    assert load.status is LoadStatus.TENDER_ACCEPTED and load.postings == []
    assert "blocked by company policy" in final.values["posting_summary"]


async def test_negotiation_by_rules_takes_no_model() -> None:
    async with open_flow(make_config(), state_url="memory", runtime="anthropic",
                         offline=True) as flow:  # fmt: skip
        assert "negotiation" not in flow.runtimes
        assert set(flow.runtimes.values()) == {"anthropic"}
