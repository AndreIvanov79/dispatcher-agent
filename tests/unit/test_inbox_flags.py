"""Flags override the tenant's `inbox` section; the default is the whole inbox."""

from __future__ import annotations

from argparse import Namespace

from dispatch.cli import _with_inbox_flags
from tests.conftest import make_config


def flags(**given: object) -> Namespace:
    return Namespace(**{"label": None, "all_mail": False, "scan": None, "days": None, **given})


def test_the_default_is_the_whole_inbox_new_mail_only() -> None:
    inbox = make_config().inbox
    assert (inbox.label, inbox.scan, inbox.recent_days) == (None, "new", 7)
    assert _with_inbox_flags(flags(), make_config()).inbox == inbox


def test_flags_override_the_config() -> None:
    config = make_config(inbox={"label": "dispatch-test"})
    assert _with_inbox_flags(flags(all_mail=True), config).inbox.label is None
    changed = _with_inbox_flags(flags(label="tenders", scan="recent", days=3), config).inbox
    assert (changed.label, changed.scan, changed.recent_days) == ("tenders", "recent", 3)
    assert config.inbox.label == "dispatch-test"  # the loaded config is not changed
