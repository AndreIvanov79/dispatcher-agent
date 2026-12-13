from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from dispatch.config import AgentRuntime
from dispatch.evals import (
    eval_extraction,
    eval_intake,
    eval_negotiation,
    print_recorded,
    print_report,
)
from dispatch.infra.audit import AuditEntry
from dispatch.runtime_langchain.scripted import offline_model_factory, scripted_model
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
