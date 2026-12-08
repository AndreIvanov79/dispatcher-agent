"""Turning inbound messages into structured loads.

Order of attempts: deterministic template parsers for known senders first,
the LLM extraction agent as fallback. Both produce `ExtractedLoad`, which is
mapped to the domain `Load` by deterministic code (`to_load`).
"""

from dispatch.extraction.mapping import to_load
from dispatch.extraction.schema import ExtractedLoad, ExtractedReference, ExtractedStop, is_complete
from dispatch.extraction.templates import run_template_parsers

__all__ = [
    "ExtractedLoad",
    "ExtractedReference",
    "ExtractedStop",
    "is_complete",
    "run_template_parsers",
    "to_load",
]
