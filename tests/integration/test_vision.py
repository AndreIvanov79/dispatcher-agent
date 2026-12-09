"""Screenshots and scans reach the model: as images when it reads them, as OCR text
otherwise, and on the wire in each provider's format."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from dispatch.config import LangChainModelConfig, OcrSettings
from dispatch.extraction import ExtractedLoad
from dispatch.extraction.attachments import ModelInput, model_input
from dispatch.flows import inbound, tender
from dispatch.flows.structured import StructuredAgent
from dispatch.intake import MailCategory, Triage
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.registry import build_providers
from dispatch.runtime_anthropic.extraction import claude_structured
from dispatch.runtime_langchain.extraction import langchain_structured
from dispatch.testing.documents import scanned_pdf, text_image
from dispatch.testing.fake_anthropic import FakeAnthropicAPI
from dispatch.testing.scenarios import template_extraction
from tests.conftest import fixture_text, make_config

TENDER = fixture_text("tender_starred_anon.txt")


def screenshot_email(body: str = "") -> MailMessage:
    return MailMessage(
        message_id="<shot@x>",
        sender="tenders@example.com",
        subject="",
        body_text=body,
        received_at=datetime(2026, 12, 1, tzinfo=UTC),
        attachments=[
            Attachment(filename="tender.png", mime_type="image/png", content=text_image(TENDER))
        ],
    )


class FakeOcr:
    name = "fake"

    def __init__(self) -> None:
        self.reads = 0

    def read(self, image: bytes) -> str:
        self.reads += 1
        return TENDER  # what a perfect OCR would return


async def test_a_model_that_reads_images_gets_them() -> None:
    data = await model_input(screenshot_email(), reads_images=True, ocr=None)
    assert isinstance(data, ModelInput)
    (image,) = data.images
    assert image.data[:2] == b"\xff\xd8" and image.filename == "tender.png"
    assert "--- Image: tender.png (attached as an image) ---" in data.text


async def test_a_text_model_gets_the_ocr_text() -> None:
    ocr = FakeOcr()
    data = await model_input(screenshot_email(), reads_images=False, ocr=ocr)
    assert isinstance(data, str) and ocr.reads == 1
    assert "(text recognized by OCR; the layout may be lost)" in data
    assert "30100001" in data


async def test_without_a_reader_the_image_is_named_as_unread() -> None:
    data = await model_input(screenshot_email(), reads_images=False, ocr=OcrSettings(engine="off"))
    assert isinstance(data, str)
    assert "tender.png (not read: no image-reading model or OCR engine)" in data


async def test_intake_looks_at_images_only_when_the_email_says_little() -> None:
    long_body = "Please see the tender details. " * 30
    data = await model_input(
        screenshot_email(long_body), reads_images=True, ocr=None, only_if_little_text=True
    )
    assert isinstance(data, str)  # enough text to sort the email: no image tokens
    data = await model_input(
        screenshot_email("fyi"), reads_images=True, ocr=None, only_if_little_text=True
    )
    assert isinstance(data, ModelInput)


async def test_a_screenshot_only_email_becomes_a_load_with_a_vision_model() -> None:
    seen: list[str | ModelInput] = []

    async def triager(data: str | ModelInput) -> Triage:
        seen.append(data)
        return Triage(
            category=MailCategory.LOAD_TENDER, confidence="high", reason="shot", shipment_ids=[]
        )

    async def extractor(data: str | ModelInput) -> ExtractedLoad:
        seen.append(data)
        assert isinstance(data, ModelInput)
        return ExtractedLoad.model_validate(template_extraction(TENDER))

    config = make_config()
    ctx = tender.TenderContext(config, build_providers(config))
    msg = screenshot_email()
    values = await inbound.classify(msg, StructuredAgent(triager, reads_images=True))
    assert values["category"] == "load_tender" and values["intake_source"] == "llm"
    result = await tender.extract(ctx, msg, StructuredAgent(extractor, reads_images=True))
    load = await ctx.providers.storage.get(result["load_id"])
    assert load.refs.shipment_id == "30100001"
    assert all(isinstance(d, ModelInput) for d in seen)


async def test_a_scan_with_a_text_model_goes_through_ocr() -> None:
    ocr = FakeOcr()
    config = make_config()
    ctx = tender.TenderContext(config, build_providers(config), ocr=ocr)
    msg = screenshot_email().model_copy(update={"attachments": [
        Attachment(filename="tender.pdf", mime_type="application/pdf",
                   content=scanned_pdf(TENDER)),
    ]})  # fmt: skip
    texts: list[str] = []

    async def extractor(data: str | ModelInput) -> ExtractedLoad:
        assert isinstance(data, str)
        texts.append(data)
        return ExtractedLoad.model_validate(template_extraction(TENDER))

    await tender.extract(ctx, msg, extractor)  # a plain callable reads text only
    assert "Scanned PDF: tender.pdf, page(s) 1 (text recognized by OCR" in texts[0]
    assert ocr.reads == 1


# --- on the wire -----------------------------------------------------------------------


async def test_openai_compatible_requests_carry_image_urls() -> None:
    from langchain_openai import ChatOpenAI

    sent: list[dict[str, Any]] = []
    triage = {"category": "load_tender", "confidence": "high", "reason": "r",
              "shipment_ids": []}  # fmt: skip

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "qwen3.6-plus",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(triage)}}],
        })  # fmt: skip

    model = ChatOpenAI(
        model="qwen3.6-plus",
        api_key="test",  # type: ignore[arg-type]
        base_url="https://dashscope.example/v1",
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    cfg = LangChainModelConfig(model="qwen3.6-plus", structured_output="provider")
    call = langchain_structured(model, cfg, Triage, "sort it", agent="intake")
    data = await model_input(screenshot_email(), reads_images=True, ocr=None)
    assert (await call(data)).category == MailCategory.LOAD_TENDER
    user = sent[0]["messages"][1]["content"]
    assert [part["type"] for part in user] == ["text", "image_url", "text"]
    assert user[0]["text"] == "Image 1: tender.png"
    url = user[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1])[:2] == b"\xff\xd8"
    assert "attached as an image" in user[2]["text"]


async def test_claude_requests_carry_base64_images() -> None:
    api = FakeAnthropicAPI()
    params = {"model": "claude-opus-5-5", "max_tokens": 1000, "system": "sort it"}
    call = claude_structured(api.client(), params, Triage, agent="intake")
    data = await model_input(screenshot_email(), reads_images=True, ocr=None)
    await call(data)
    (request,) = api.requests
    content = request["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text"]
    source = content[1]["source"]
    assert (source["type"], source["media_type"]) == ("base64", "image/jpeg")


# --- the real engines (local, no network) ----------------------------------------------


def test_rapidocr_reads_a_synthetic_screenshot() -> None:
    pytest.importorskip("rapidocr")
    from dispatch.extraction.ocr import RapidOcrEngine

    text = RapidOcrEngine().read(text_image("Shipment ID: 30100001\nPickup: DENVER, CO"))
    assert "30100001" in text and "DENVER" in text.upper()


def test_tesseract_when_installed() -> None:
    pytest.importorskip("pytesseract")
    from dispatch.extraction.ocr import ocr_engine

    engine = ocr_engine(OcrSettings(engine="tesseract"))
    if engine is None:
        pytest.skip("the tesseract binary is not installed")
    assert "30100001" in engine.read(text_image("Shipment ID: 30100001"))
