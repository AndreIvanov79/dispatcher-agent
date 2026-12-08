"""langchain runtime: the tenant chooses the model; presets are data, not code."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from dispatch.config import LangChainModelConfig
from dispatch.runtime_langchain import models
from dispatch.runtime_langchain.extraction import ExtractionError, langchain_extractor
from dispatch.runtime_langchain.scripted import extraction_script, scripted_model
from dispatch.testing.scenarios import fixed_extraction
from tests.conftest import fixture_text, golden


def test_settings_pass_through_to_init_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_init(model: str, **kwargs: Any) -> str:
        seen.update(model=model, **kwargs)
        return "model"

    monkeypatch.setattr(models, "init_chat_model", fake_init)
    monkeypatch.setenv("LOCAL_KEY", "secret")
    cfg = LangChainModelConfig(
        model="openai:qwen3-32b",
        base_url="http://localhost:8000/v1",
        api_key_env="LOCAL_KEY",
        options={"temperature": 0, "timeout": 30},
    )
    models.build_chat_model(cfg)
    assert seen == {
        "model": "openai:qwen3-32b",
        "model_provider": None,
        "base_url": "http://localhost:8000/v1",
        "api_key": "secret",
        "temperature": 0,
        "timeout": 30,
    }


def test_local_ollama_model_is_built_without_network() -> None:
    model = models.build_chat_model(
        LangChainModelConfig(model="ollama:qwen3:8b", base_url="http://localhost:11434")
    )
    assert type(model).__name__ == "ChatOllama"
    assert model.model == "qwen3:8b"  # type: ignore[attr-defined]


def test_openai_compatible_local_server() -> None:
    model = models.build_chat_model(
        LangChainModelConfig(
            model="openai:local-model",
            base_url="http://localhost:1234/v1",
            options={"api_key": "not-needed"},
        )
    )
    assert type(model).__name__ == "ChatOpenAI"
    assert model.openai_api_base == "http://localhost:1234/v1"  # type: ignore[attr-defined]


def test_missing_model_and_missing_key_are_clear_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match=r"langchain\.agents\.default\.model"):
        models.build_chat_model(LangChainModelConfig())
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(ValueError, match="NO_SUCH_KEY"):
        models.build_chat_model(LangChainModelConfig(model="openai:x", api_key_env="NO_SUCH_KEY"))


def test_missing_provider_package_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_init(model: str, **kwargs: Any) -> Any:
        raise ImportError("Unable to import langchain_mistralai")

    monkeypatch.setattr(models, "init_chat_model", fake_init)
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    with pytest.raises(ImportError, match=r"uv sync --extra mistral`"):
        models.build_chat_model(LangChainModelConfig(model="mistralai:mistral-large"))
    with pytest.raises(ImportError, match=r"e\.g\. `uv sync --extra ollama`"):
        models.build_chat_model(LangChainModelConfig(model="groq:llama-4"))


@pytest.mark.parametrize("mode", ["auto", "provider"])
async def test_json_schema_structured_output(mode: str) -> None:
    payload = golden("tender_starred_anon")["expected"]
    model = scripted_model(extraction_script(fixed_extraction(payload)))
    extract = langchain_extractor(model, LangChainModelConfig(structured_output=mode))  # type: ignore[arg-type]
    got = await extract(fixture_text("tender_starred_anon.txt"))
    assert got.shipment_id == "30100001"
    (sent,) = model.seen_kwargs
    assert sent["response_format"]["type"] == "json_schema"
    assert "tools" not in sent  # no empty tool list: some providers reject `tools: []`


async def test_tool_structured_output_for_models_without_json_schema() -> None:
    """`structured_output: tool` offers the schema as a tool; the model answers by calling it."""
    payload = golden("tender_starred_anon")["expected"]

    def script(messages: list[Any]) -> AIMessage:
        return AIMessage(
            content="", tool_calls=[{"name": "ExtractedLoad", "args": payload, "id": "call_1"}]
        )

    model = scripted_model(script)
    extract = langchain_extractor(model, LangChainModelConfig(structured_output="tool"))
    got = await extract("tender text")
    assert got.shipment_id == "30100001"
    (sent,) = model.seen_kwargs
    assert sent["tools"] == ["ExtractedLoad"]
    assert "response_format" not in sent


async def test_unparseable_answers_are_retried_then_fail_clearly() -> None:
    answers = iter(["not json", '{"also": "wrong"}', "still not"])
    model = scripted_model(lambda messages: AIMessage(content=next(answers)))
    extract = langchain_extractor(model, LangChainModelConfig(structured_output="provider"))
    with pytest.raises(ExtractionError, match="no valid ExtractedLoad"):
        await extract("tender text")
    assert len(model.seen_kwargs) == 3
