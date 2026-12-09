"""Evals on the golden set with the tenant's configured models (`dispatch-spike eval`).

    extraction: field accuracy per case and overall (target: 95%)
    intake:     classification accuracy on the labelled emails

A case with "render": "screenshot" or "scan" feeds the fixture text as a picture (an
image attachment, or an image-only PDF), so the image path is measured too: the
model reads it when `reads_images` is set, local OCR otherwise.

Each case is one model call, billed by the provider. `offline` runs the same wiring
with scripted models (only template emails can be extracted offline).
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dispatch.config import AgentRuntime, TenantConfig
from dispatch.extraction import ExtractedLoad
from dispatch.extraction.attachments import ModelInput, model_input, reads_images
from dispatch.extraction.scoring import Score, score
from dispatch.flows.structured import structured_call
from dispatch.intake import Triage
from dispatch.ports.mail import Attachment, MailMessage
from dispatch.runtime_anthropic.client import make_client
from dispatch.runtime_langchain.models import build_chat_model

EVALS_DIR = Path("tests/evals")
TARGET = 0.95


@dataclass
class CaseResult:
    name: str
    score: Score | None = None
    error: str | None = None


@dataclass
class Report:
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> Score:
        result = Score()
        for case in self.cases:
            if case.score is not None:
                result = result.add(case.score)
        return result


def _caller[T: BaseModel](
    agent: str,
    schema: type[T],
    config: TenantConfig,
    runtime: AgentRuntime | None,
    offline: bool,
) -> Callable[[str | ModelInput], Awaitable[T]]:
    if offline:
        from dispatch.runtime_langchain.scripted import offline_model_factory
        from dispatch.testing.fake_anthropic import FakeAnthropicAPI

        fake = FakeAnthropicAPI().client()
        model_factory: Any = offline_model_factory
        client: Any = lambda: fake  # noqa: E731
    else:
        model_factory = lambda name: build_chat_model(config.langchain.model_for(name))  # noqa: E731
        client = lambda: make_client(config.anthropic)  # noqa: E731
    return structured_call(
        agent,
        schema,
        config=config,
        runtime=runtime or config.runtime_for(agent),
        model_factory=model_factory,
        claude_client=client,
    )


async def eval_extraction(
    config: TenantConfig,
    *,
    runtime: AgentRuntime | None = None,
    offline: bool = False,
    evals_dir: Path = EVALS_DIR,
) -> Report:
    call = _caller("extraction", ExtractedLoad, config, runtime, offline)
    report = Report()
    for path in sorted((evals_dir / "golden").glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        text = (evals_dir.parent / case["input"]).read_text(encoding="utf-8")
        expected = case.get("expected")
        if expected is None:  # the same document as another case, drawn as a picture
            same = evals_dir / "golden" / f"{case['expected_from']}.json"
            expected = json.loads(same.read_text(encoding="utf-8"))["expected"]
        try:
            data: str | ModelInput = text
            if render := case.get("render"):
                data = await model_input(
                    pictured(text, render), reads_images=reads_images(call), ocr=config.ocr
                )
            got = await call(data)
        except Exception as exc:  # one bad case must not hide the others
            report.cases.append(CaseResult(path.stem, error=f"{type(exc).__name__}: {exc}"))
            continue
        report.cases.append(CaseResult(path.stem, score(got, expected)))
    return report


def pictured(text: str, render: str) -> MailMessage:
    """An email whose only content is `text` as a screenshot or a scanned PDF."""
    from dispatch.testing.documents import scanned_pdf, text_image

    attachment = (
        Attachment(filename="tender.png", mime_type="image/png", content=text_image(text))
        if render == "screenshot"
        else Attachment(filename="tender.pdf", mime_type="application/pdf",
                        content=scanned_pdf(text))
    )  # fmt: skip
    return MailMessage(
        message_id=f"<eval-{render}@example>",
        sender="tenders@example.com",
        subject="",
        body_text="",
        received_at=datetime(2026, 12, 1, tzinfo=UTC),
        attachments=[attachment],
    )


async def eval_intake(
    config: TenantConfig,
    *,
    runtime: AgentRuntime | None = None,
    offline: bool = False,
    evals_dir: Path = EVALS_DIR,
) -> Report:
    call = _caller("intake", Triage, config, runtime, offline)
    labels = json.loads((evals_dir / "intake.json").read_text(encoding="utf-8"))["cases"]
    report = Report()
    for name, expected in sorted(labels.items()):
        text = (evals_dir.parent / "fixtures" / "emails" / name).read_text(encoding="utf-8")
        try:
            got = await call(text)
        except Exception as exc:
            report.cases.append(CaseResult(name, error=f"{type(exc).__name__}: {exc}"))
            continue
        ok = got.category == expected
        misses = [] if ok else [("category", expected, f"{got.category.value}: {got.reason}")]
        report.cases.append(CaseResult(name, Score(int(ok), 1, misses)))
    return report


def print_report(title: str, report: Report) -> bool:
    """Print and return whether the target was met."""
    print(f"\n{title}")
    for case in report.cases:
        if case.error:
            print(f"  {case.name}: ERROR {case.error}")
            continue
        assert case.score is not None
        s = case.score
        print(f"  {case.name}: {s.correct}/{s.total} ({s.accuracy:.0%})")
        for path, expected, got in s.misses:
            print(f"      {path}: expected {expected!r}, got {got!r}")
    total = report.total
    errors = sum(1 for c in report.cases if c.error)
    met = total.accuracy >= TARGET and not errors
    print(f"  overall: {total.correct}/{total.total} = {total.accuracy:.1%} "
          f"(target {TARGET:.0%}){f', {errors} error(s)' if errors else ''}"
          f" → {'OK' if met else 'BELOW TARGET'}")  # fmt: skip
    return met
