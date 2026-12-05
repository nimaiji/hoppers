"""Read and write ``.env`` files, and read allow lists from the environment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, MutableMapping

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return re.sub(r"\\(.)", lambda m: {"n": "\n"}.get(m.group(1), m.group(1)), raw[1:-1])
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        return raw[1:-1]
    return re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def quote(value: str) -> str:
    if value and re.fullmatch(r"[A-Za-z0-9_@%+=:,./-]+", value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.lstrip().startswith("#"):
            out[m.group(1)] = _unquote(m.group(2))
    return out


def read_env(path: str | Path = ".env") -> dict[str, str]:
    p = Path(path)
    return parse_env(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_env(path: str | Path = ".env", *, override: bool = False,
             environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Load a ``.env`` file into ``os.environ`` (existing variables win unless *override*).
    Returns what the file contained.  Call it once at start-up, before building connectors."""
    env = os.environ if environ is None else environ
    values = read_env(path)
    for k, v in values.items():
        if override or k not in env:
            env[k] = v
    return values


def write_env(path: str | Path, updates: Mapping[str, str]) -> None:
    """Set keys in a ``.env`` file, keeping every other line, with owner-only permissions."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    pending = dict(updates)
    for i, line in enumerate(lines):
        m = _LINE.match(line)
        if m and m.group(1) in pending and not line.lstrip().startswith("#"):
            lines[i] = f"{m.group(1)}={quote(pending.pop(m.group(1)))}"
    lines += [f"{k}={quote(v)}" for k, v in pending.items()]
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, p)
    os.chmod(p, 0o600)


def ensure_ignored(env_path: str | Path) -> str | None:
    """Make sure git ignores the env file.  Returns a note when something was changed or needs care."""
    p = Path(env_path).resolve()
    d = p.parent
    gi = d / ".gitignore"
    if not gi.exists() and not (d / ".git").exists():
        return None
    text = gi.read_text(encoding="utf-8") if gi.exists() else ""
    names = {ln.strip().lstrip("/") for ln in text.splitlines()}
    if p.name in names or ".env*" in names or "*.env" in names:
        return None
    gi.write_text(text + ("" if text.endswith("\n") or not text else "\n") + p.name + "\n", encoding="utf-8")
    return f"added {p.name} to {gi.name} so the secrets are not committed"


def allow_from_env(environ: Mapping[str, str] | None = None) -> dict[str, list[str] | str]:
    """Build ``Router(allow=...)`` from ``HOPPERS_ALLOW_<CHANNEL>`` variables.

    ``HOPPERS_ALLOW_TELEGRAM=alice,98765`` allows those senders or chats; ``*`` allows anyone.
    The channel name is the lowercase suffix (``HOPPERS_ALLOW_SMS`` for Twilio)."""
    env = os.environ if environ is None else environ
    out: dict[str, list[str] | str] = {}
    for k, v in env.items():
        if k.startswith("HOPPERS_ALLOW_") and v.strip():
            items = [x.strip() for x in v.split(",") if x.strip()]
            out[k[len("HOPPERS_ALLOW_"):].lower()] = "*" if items == ["*"] else items
    return out
