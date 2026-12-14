from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from dispatch.config import AgentRuntime
from dispatch.evals import (
    eval_extraction,
    eval_intake,
    eval_negotiation,
    eval_truck_dispatch,
    print_recorded,
    print_report,
)
from dispatch.infra.audit import AuditEntry
from dispatch.runtime_langchain.scripted import (
    offline_model_factory,
    scenario_script,
    scripted_model,
)
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import SCENARIOS, truck_dispatch_by
from tests.conftest import TESTS, make_config


async def test_offline_evals_run_the_real_wiring(capsys: object) -> None:
    intake = await eval_intake(make_config(), offline=True, evals_dir=TESTS / "evals")
    assert intake.total.accuracy == 1.0 and len(intake.cases) == 8
    assert print_report("intake", intake) is True

    extraction = await eval_extraction(make_config(), offline=True, evals_dir=TESTS / "evals")
    by_name = {c.name: c for c in extraction.cases}
    tender = by_name["tender_starred_anon"].score
    assert tender is not None and tender.accuracy == 1.0
    # offline models read only template emails: the others are reported, not hidden
    assert by_name["broker_offer_freeform_anon"].error
    assert by_name["rate_confirmation_dispatch_anon"].error
    assert print_report("extraction", extraction) is False


# --- negotiation: the agent against the rules -------------------------------------------


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_an_agent_that_follows_the_rules_scores_full(runtime: AgentRuntime) -> None:
    report = await eval_negotiation(make_config(), runtime=runtime, offline=True)
    assert len(report.cases) == 16 and report.total.accuracy == 1.0
    assert not [c for c in report.cases if c.error]


def silent(agent: str) -> BaseChatModel:
    """A negotiation model that answers in words and calls nothing."""
    if agent == "negotiation":
        return scripted_model(lambda messages: AIMessage(content="Countered."))
    return offline_model_factory(agent)


async def test_an_agent_that_acts_in_words_only_is_caught(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = await eval_negotiation(make_config(), offline=True, model_factory=silent)
    right = sorted(c.name for c in report.cases if c.score and c.score.accuracy == 1.0)
    assert right == [
        "already_booked",
        "answer_above_max_after_our_counter",
        "nobody_passed",
        "phone_offer_above_max",
    ]  # the rules wait: doing nothing is right
    above = next(c for c in report.cases if c.name == "above_max").score
    assert above is not None
    assert above.misses == [("missed", "counter Dispatch 123456 (MC 123456) at $805.00", "nothing")]
    assert print_report("negotiation", report) is False
    assert "missed: expected 'counter Dispatch 123456" in capsys.readouterr().out


def test_live_verdicts_are_summed_up(capsys: pytest.CaptureFixture[str]) -> None:
    now = datetime.now(UTC)
    entries = [
        AuditEntry(event="negotiation.judged", at=now, data={"verdict": "right"}),
        AuditEntry(event="negotiation.judged", at=now, data={
            "verdict": "missed", "load_id": "ld_1", "expected": "counter X at $805.00",
            "got": "nothing"}),
        AuditEntry(event="negotiation.judged", at=now - timedelta(days=40),
                   data={"verdict": "wrong_args"}),
    ]  # fmt: skip
    counts = print_recorded(entries, days=30)
    assert counts == {"right": 1, "missed": 1}
    out = capsys.readouterr().out
    assert "right 1/2 = 50.0%" in out and "missed: 1" in out
    assert "load ld_1: missed, rules: counter X at $805.00; agent: nothing" in out
    print_recorded([], days=30)
    assert "none (in `negotiation.mode: rules`" in capsys.readouterr().out


# --- truck dispatch: the agent's list against the rules' shortlist ------------------------


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_a_dispatch_agent_that_keeps_to_the_truck_scores_full(runtime: AgentRuntime) -> None:
    report = await eval_truck_dispatch(make_config(), runtime=runtime, offline=True)
    assert len(report.cases) == 9 and report.total.accuracy == 1.0
    assert not [c for c in report.cases if c.error]


def best_paid(view: dict[str, Any]) -> list[dict[str, Any]]:
    """A lazy dispatcher: the highest posted rates, whatever the truck can do."""
    return sorted(view["loads"], key=lambda load: -(load["posted_rate"] or 0))


def lazy(agent: str) -> BaseChatModel:
    if agent == "truck_dispatch":
        return scripted_model(scenario_script(truck_dispatch_by(best_paid)))
    return offline_model_factory(agent)


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_a_dispatch_agent_that_takes_the_best_paid_loads_is_caught(
    runtime: AgentRuntime,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenarios = {**SCENARIOS, "truck_dispatch": truck_dispatch_by(best_paid)}
    fake = FakeAnthropicAPI(scenarios=scenarios)
    monkeypatch.setattr("dispatch.testing.fake_anthropic.FakeAnthropicAPI", lambda: fake)
    report = await eval_truck_dispatch(
        make_config(), runtime=runtime, offline=True, model_factory=lazy
    )
    right = [c.name for c in report.cases if c.score and c.score.accuracy == 1.0]
    assert right == ["reefer_with_no_loads"]  # nothing on the board: nothing taken
    van = next(c for c in report.cases if c.name == "van_in_savannah").score
    assert van is not None
    ((verdict, expected, got),) = van.misses
    assert verdict == "excluded" and expected.startswith("first pick one of mockboard:SB-1001")
    assert "mockboard:SB-2005 cannot deliver by 12/15" in got
    assert print_report("truck_dispatch", report) is False
    assert "excluded: expected 'first pick one of" in capsys.readouterr().out


def test_live_dispatch_agent_verdicts_are_summed_up(capsys: pytest.CaptureFixture[str]) -> None:
    now = datetime.now(UTC)
    entries = [
        AuditEntry(event="truck_dispatch.judged", at=now, data={"verdict": "right"}),
        AuditEntry(event="truck_dispatch.judged", at=now, data={
            "verdict": "excluded", "load_id": "av_1", "expected": "first pick one of A, B",
            "got": "C, A", "why": "C cannot deliver by 12/15"}),
    ]  # fmt: skip
    assert print_recorded(entries, what="truck_dispatch") == {"right": 1, "excluded": 1}
    out = capsys.readouterr().out
    assert "dispatch agent on trucks marked free, last 30 days: 2 judged" in out
    assert "truck run av_1: excluded, rules: first pick one of A, B; agent: C, A " in out
    assert "(C cannot deliver by 12/15)" in out
    print_recorded([], what="truck_dispatch")
    assert "none (in `truck_dispatch.mode: rules`" in capsys.readouterr().out
