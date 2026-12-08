"""System prompts shared by both agent runtimes (Markdown files next to this module)."""

from __future__ import annotations

from importlib import resources


def load_prompt(name: str, **values: str) -> str:
    text = resources.files(__name__).joinpath(f"{name}.md").read_text("utf-8")
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text
