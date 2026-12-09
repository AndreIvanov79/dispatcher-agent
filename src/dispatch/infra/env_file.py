""".env: the one place for credentials, tokens and people's ids.

`update_env_file` sets keys in place (other lines and comments stay), writes the file
atomically and leaves it readable by its owner only. `reload_env` re-reads chosen
keys into the process environment, so a running worker picks up a re-authorization.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from dotenv import dotenv_values, find_dotenv

_SAFE = re.compile(r"^[A-Za-z0-9_./:@+=,-]*$")


def env_path() -> Path:
    """The .env the CLI loads: the nearest one up from the working directory."""
    return Path(find_dotenv(usecwd=True) or ".env")


def write_private(path: Path, text: str) -> None:
    """Atomically replace `path`, readable by the owner only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _line(key: str, value: str) -> str:
    if _SAFE.match(value):
        return f"{key}={value}"
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'{key}="{escaped}"'


def update_env_file(path: Path, values: Mapping[str, str]) -> None:
    """Set `values` in the env file: replace existing lines, append the rest."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pending = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip().removeprefix("export ").strip()
        if "=" in line and not line.lstrip().startswith("#") and key in pending:
            out.append(_line(key, pending.pop(key)))
        else:
            out.append(line)
    out += [_line(k, v) for k, v in pending.items()]
    write_private(path, "\n".join(out) + "\n")


def reload_env(keys: Iterable[str], path: Path | None = None) -> None:
    """Copy `keys` from the env file into os.environ (the file wins)."""
    values = dotenv_values(path or env_path())
    for key in keys:
        if value := values.get(key):
            os.environ[key] = value
