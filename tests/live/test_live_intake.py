"""Intake accuracy on the labelled set (tests/evals/intake.json) with real models.

Costs money: one call per labelled email (7 now). Run explicitly: make test-live.
"""

from __future__ import annotations

import json
import os

import pytest
from dotenv import load_dotenv

from dispatch.config import AnthropicSettings, ClaudeModelConfig, LangChainModelConfig
from dispatch.intake import Triage
from dispatch.prompts import load_prompt
from dispatch.runtime_anthropic.client import make_client, request_params
from dispatch.runtime_anthropic.extraction import claude_structured
from dispatch.runtime_langchain.extraction import langchain_structured
from dispatch.runtime_langchain.models import build_chat_model
from tests.conftest import TESTS, fixture_text

pytestmark = pytest.mark.live
load_dotenv(override=False)

LABELS: dict[str, str] = json.loads((TESTS / "evals" / "intake.json").read_text())["cases"]
TEST_MODEL = os.environ.get("DISPATCH_TEST_MODEL")


async def _score(call: object) -> None:
    wrong = {}
    for name, expected in LABELS.items():
        got = await call(fixture_text(name))  # type: ignore[operator]
        if got.category != expected:
            wrong[name] = f"{got.category} (expected {expected}): {got.reason}"
    accuracy = 1 - len(wrong) / len(LABELS)
    print(f"\nintake accuracy {accuracy:.0%} on {len(LABELS)} emails")
    assert not wrong, wrong


@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
async def test_claude_intake_on_the_labelled_set() -> None:
    settings = AnthropicSettings()
    params = request_params(ClaudeModelConfig(), settings, system=load_prompt("intake"))
    await _score(claude_structured(make_client(settings), params, Triage, agent="intake"))


@pytest.mark.skipif(not TEST_MODEL, reason="DISPATCH_TEST_MODEL not set")
async def test_langchain_intake_on_the_labelled_set() -> None:
    cfg = LangChainModelConfig(
        model=TEST_MODEL,
        base_url=os.environ.get("DISPATCH_TEST_BASE_URL"),
        options={"temperature": 0},
    ).resolved()
    call = langchain_structured(
        build_chat_model(cfg), cfg, Triage, load_prompt("intake"), agent="intake"
    )
    await _score(call)
