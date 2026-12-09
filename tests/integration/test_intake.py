"""Intake on both runtimes, offline: rules first, the model otherwise."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dispatch.flows.structured import structured_call
from dispatch.intake import MailCategory, Triage, triage, triage_by_rules
from dispatch.runtime_langchain.scripted import ScriptedChatModel, offline_model_factory
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import template_triage
from tests.conftest import TESTS, fixture_text, make_config

LABELS: dict[str, str] = json.loads((TESTS / "evals" / "intake.json").read_text())["cases"]


def test_a_recognized_template_needs_no_model() -> None:
    found = triage_by_rules(fixture_text("tender_starred_anon.txt"))
    assert found is not None
    result, source = found
    assert (result.category, result.confidence) == (MailCategory.LOAD_TENDER, "high")
    assert result.carries_load and source.startswith("template:")
    assert result.shipment_ids


async def test_unknown_senders_go_to_the_model() -> None:
    asked: list[str] = []

    async def llm(text: str) -> Triage:
        asked.append(text)
        return Triage(category="other", confidence="low", reason="r", shipment_ids=[])

    body = fixture_text("invoice_other_anon.txt")
    result, source = await triage(f"From: x\n\n{body}", body, llm)
    assert (result.category, source) == (MailCategory.OTHER, "llm")
    assert not result.carries_load
    assert asked and body in asked[0]


@pytest.mark.parametrize(("name", "category"), sorted(LABELS.items()))
def test_offline_triage_covers_the_labelled_set(name: str, category: str) -> None:
    assert template_triage(fixture_text(name))["category"] == category


@pytest.mark.parametrize("runtime", ["langchain", "anthropic"])
async def test_intake_runs_on_both_runtimes(runtime: str) -> None:
    fake = FakeAnthropicAPI()
    models: dict[str, ScriptedChatModel] = {}

    def factory(agent: str) -> Any:
        models[agent] = offline_model_factory(agent)  # type: ignore[assignment]
        return models[agent]

    call = structured_call(
        "intake",
        Triage,
        config=make_config(),
        runtime=runtime,  # type: ignore[arg-type]
        model_factory=factory,
        claude_client=fake.client,
    )
    result = await call(fixture_text("rate_confirmation_anon.txt"))
    assert result.category is MailCategory.RATE_CONFIRMATION
    if runtime == "anthropic":
        (request,) = fake.requests_for("intake")
        assert "freight dispatch" in json.dumps(request["system"])
        assert "category" in request["output_config"]["format"]["schema"]["properties"]
    else:
        fmt = models["intake"].seen_kwargs[0]["response_format"]
        assert fmt["json_schema"]["name"] == "Triage"
