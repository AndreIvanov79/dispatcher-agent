"""A deployment's people and credentials come from .env, never from the YAML."""

from __future__ import annotations

from pathlib import Path

import pytest

from dispatch.config import TenantConfig, dispatchers_from_env
from dispatch.infra.env_file import reload_env, update_env_file

EXAMPLE = Path("config/tenant.example.yaml")


def test_dispatchers_come_from_env() -> None:
    people = dispatchers_from_env(" Anna Lee:111 , Boris:222,")
    assert [(d.name, d.telegram_id) for d in people] == [("Anna Lee", 111), ("Boris", 222)]
    assert dispatchers_from_env(None) == []
    with pytest.raises(ValueError, match="Name:telegram_id"):
        dispatchers_from_env("Anna")
    with pytest.raises(ValueError, match="Name:telegram_id"):
        dispatchers_from_env("Anna:abc")


def test_config_reads_dispatchers_from_the_environment() -> None:
    cfg = TenantConfig.from_yaml(EXAMPLE, environ={"DISPATCHERS": "Anna:111"})
    assert [(d.name, d.telegram_id) for d in cfg.dispatchers] == [("Anna", 111)]
    assert TenantConfig.from_yaml(EXAMPLE, environ={}).dispatchers == []


def test_ids_in_the_yaml_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "tenant.yaml"
    path.write_text(EXAMPLE.read_text() + "\ndispatchers:\n  - {name: Anna, telegram_id: 111}\n")
    with pytest.raises(ValueError, match=r"dispatchers go to \.env"):
        TenantConfig.from_yaml(path, environ={})


def test_example_config_holds_no_ids_or_secrets() -> None:
    text = EXAMPLE.read_text()
    for word in ("telegram_id:", "group_chat_id:", "token_file", "refresh_token"):
        assert word not in text, word


def test_update_env_file_keeps_other_lines(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("# comment\nA=1\n# B=commented\nexport B=2\n")
    update_env_file(path, {"B": "two words", "C": "1//x-y_z"})
    assert path.read_text() == '# comment\nA=1\n# B=commented\nB="two words"\nC=1//x-y_z\n'
    assert path.stat().st_mode & 0o777 == 0o600
    update_env_file(tmp_path / "new.env", {"A": "1"})
    assert (tmp_path / "new.env").read_text() == "A=1\n"


def test_reload_env_lets_the_file_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".env"
    path.write_text('X_TOKEN="new"\nOTHER=1\n')
    monkeypatch.setenv("X_TOKEN", "old")
    monkeypatch.delenv("OTHER", raising=False)
    reload_env(["X_TOKEN"], path)
    import os

    assert os.environ["X_TOKEN"] == "new" and "OTHER" not in os.environ
