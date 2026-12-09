"""Real model calls. Run explicitly (`make test-live`); skipped without credentials.

- anthropic runtime: Claude via the Anthropic SDK (ANTHROPIC_API_KEY; costs money).
- langchain runtime: any model, with its key in .env:
  DISPATCH_TEST_MODEL=alibaba:qwen-plus  (or zai:glm-5.1, deepseek:deepseek-chat, ...)
  [DISPATCH_TEST_BASE_URL=...]  e.g. another Alibaba Cloud region
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

from dispatch.config import AnthropicSettings, ClaudeModelConfig, LangChainModelConfig
from dispatch.extraction import ExtractedLoad
from dispatch.prompts import load_prompt
from dispatch.runtime_anthropic.client import (
    check_stop,
    make_client,
    request_params,
    stream_message,
)
from dispatch.runtime_langchain.extraction import langchain_extractor
from dispatch.runtime_langchain.models import build_chat_model
from tests.conftest import TESTS, fixture_text, golden

pytestmark = pytest.mark.live
load_dotenv(override=False)  # keys from .env, as the CLI does

KEY_FIELDS = ["document_type", "shipment_id", "equipment", "linehaul_rate_usd", "weight_lbs"]
CASES = [
    ("tender_starred_anon.txt", "tender_starred_anon"),
    ("broker_offer_freeform_anon.txt", "broker_offer_freeform_anon"),
]


def _assert_matches_golden(got: ExtractedLoad, case: str) -> None:
    expected = golden(case)["expected"]
    for field in KEY_FIELDS:
        if expected[field] is not None:
            assert getattr(got, field) == expected[field], field
    got_stops = [
        (s.type, s.city.lower(), s.state, s.appointment_local, s.timezone) for s in got.stops
    ]
    exp_stops = [
        (s["type"], s["city"].lower(), s["state"], s["appointment_local"], s["timezone"])
        for s in expected["stops"]
    ]
    assert got_stops == exp_stops


@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
@pytest.mark.parametrize(("fixture", "case"), CASES)
async def test_claude_extraction_matches_golden(fixture: str, case: str) -> None:
    settings = AnthropicSettings()
    params = request_params(ClaudeModelConfig(), settings, system=load_prompt("extraction"))
    message = await stream_message(
        make_client(settings),
        params,
        messages=[{"role": "user", "content": fixture_text(fixture)}],
        output_format=ExtractedLoad,
    )
    check_stop("extraction", message)
    _assert_matches_golden(message.parsed_output, case)


TEST_MODEL = os.environ.get("DISPATCH_TEST_MODEL")


@pytest.mark.skipif(not TEST_MODEL, reason="DISPATCH_TEST_MODEL not set")
async def test_langchain_extraction_with_configured_model() -> None:
    cfg = LangChainModelConfig(
        model=TEST_MODEL,
        base_url=os.environ.get("DISPATCH_TEST_BASE_URL"),
        options={"temperature": 0},
    ).resolved()
    extract = langchain_extractor(build_chat_model(cfg), cfg)
    got = await extract(fixture_text("tender_starred_anon.txt"))
    # not every model is held to the full golden set; the wiring is what matters
    assert got.shipment_id == "30100001"


@pytest.mark.skipif(not TEST_MODEL, reason="DISPATCH_TEST_MODEL not set")
async def test_langchain_field_accuracy_on_the_golden_set() -> None:
    """The phase 1 bar: 95% of fields across the golden set (one call per case)."""
    from dispatch.evals import TARGET, eval_extraction, print_report
    from tests.conftest import make_config

    config = make_config(
        langchain={
            "agents": {
                "default": {
                    "model": TEST_MODEL,
                    "base_url": os.environ.get("DISPATCH_TEST_BASE_URL"),
                    "options": {"temperature": 0},
                }
            }
        }
    )
    report = await eval_extraction(config, runtime="langchain", evals_dir=TESTS / "evals")
    print_report(f"extraction eval ({TEST_MODEL})", report)
    assert not [c.name for c in report.cases if c.error]
    assert report.total.accuracy >= TARGET
