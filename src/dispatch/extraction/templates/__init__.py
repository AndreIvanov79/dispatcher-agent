"""Deterministic parsers for known tender formats (tried before the LLM)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from dispatch.extraction.schema import ExtractedLoad
from dispatch.extraction.templates import ab_tender


@dataclass(frozen=True)
class TemplateParser:
    name: str
    matches: Callable[[str], bool]
    parse: Callable[[str], ExtractedLoad]


TEMPLATE_PARSERS: list[TemplateParser] = [
    TemplateParser(ab_tender.NAME, ab_tender.matches, ab_tender.parse),
]


def run_template_parsers(text: str) -> tuple[str, ExtractedLoad] | None:
    """Return (parser name, result) from the first parser that recognizes the text."""
    for parser in TEMPLATE_PARSERS:
        if parser.matches(text):
            return parser.name, parser.parse(text)
    return None
