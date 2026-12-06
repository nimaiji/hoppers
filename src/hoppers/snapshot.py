"""Snapshots: save the state of a Hoppers service to one file, and load it back.

A snapshot holds the sessions, the long-term memory and any extra stores
(such as a :class:`~hoppers.toolchain.KeyValueStore`) you name.  It is one
portable file: gzip-compressed JSON with a format version and a checksum.

    snap = await hop.snapshot(app, sessions=store, extras={"kv": kv})
    snap.save("backup.hsnap")

    snap = hop.Snapshot.load("backup.hsnap")
    await hop.restore(snap, app, sessions=store, extras={"kv": kv})

``sessions`` is a :class:`SessionStore` or a plain ``dict[str, Session]``.
Long-term memory is taken from ``app`` unless you pass ``memory=``.  Every
store must have ``export_all()`` and ``import_all(data, replace=...)``
(sync or async); the built-in stores do.

Restore checks everything before it changes anything: unknown roles, a
section the target cannot take, and a damaged file all fail up front.
Snapshots do not carry the idempotency cache, metrics or queue contents.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hoppers.core.session import Session

FORMAT = "hoppers-snapshot"
VERSION = 1


class SnapshotError(RuntimeError):
    """The snapshot is damaged, from a newer format, or does not fit the target."""


def _checksum(sections: dict[str, Any]) -> str:
    body = json.dumps(sections, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(body.encode()).hexdigest()


@dataclass
class Snapshot:
    """The saved state: ``sections`` maps ``sessions``, ``memory`` and ``extras``."""

    sections: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    hoppers_version: str = ""

    # -- file format -----------------------------------------------------

    def dumps(self, *, compress: bool = True) -> bytes:
        doc = {
            "format": FORMAT,
            "version": VERSION,
            "created": self.created,
            "hoppers": self.hoppers_version,
            "checksum": _checksum(self.sections),
            "sections": self.sections,
        }
        raw = json.dumps(doc, separators=(",", ":")).encode()
        return gzip.compress(raw, mtime=0) if compress else raw

    @classmethod
    def loads(cls, data: bytes) -> Snapshot:
        try:
            if data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
            doc = json.loads(data)
        except Exception as e:
            raise SnapshotError(f"not a snapshot file: {e}") from e
        if not isinstance(doc, dict) or doc.get("format") != FORMAT:
            raise SnapshotError("not a Hoppers snapshot")
        if int(doc.get("version", 0)) > VERSION:
            raise SnapshotError(
                f"snapshot format {doc['version']} is newer than this Hoppers reads ({VERSION}); upgrade hoppers"
            )
        sections = doc.get("sections")
        if not isinstance(sections, dict) or doc.get("checksum") != _checksum(sections):
            raise SnapshotError("snapshot is damaged (checksum mismatch)")
        return cls(sections, created=float(doc.get("created", 0)), hoppers_version=str(doc.get("hoppers", "")))

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the file atomically. A ``.json`` suffix writes it uncompressed."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".snapshot-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.dumps(compress=p.suffix != ".json"))
            os.replace(tmp, p)
        except BaseException:
            os.unlink(tmp)
            raise
        return p

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Snapshot:
        return cls.loads(Path(path).read_bytes())

    # -- summary ---------------------------------------------------------

    def counts(self) -> dict[str, int]:
        """How many items each section holds (extras as ``extras.<name>``)."""
        out: dict[str, int] = {}
        for name, data in self.sections.items():
            if name == "extras":
                for k, v in data.items():
                    out[f"extras.{k}"] = len(v)
            else:
                out[name] = len(data)
        return out


async def _maybe(x: Any) -> Any:
    return await x if inspect.isawaitable(x) else x


def _memory_store(app: Any, memory: Any) -> Any:
    if memory is not None:
        return memory
    mem = getattr(app, "_memory", None)
    return getattr(mem, "store", None)


async def _export_sessions(src: Any) -> list[dict]:
    if isinstance(src, dict):
        return [{**s.to_dict(), "holder": None} for s in src.values()]
    if not hasattr(src, "export_all"):
        raise SnapshotError(f"{type(src).__name__} cannot be snapshotted: it has no export_all()")
    return await src.export_all()


async def snapshot(
    app: Any = None,
    *,
    sessions: Any = None,
    memory: Any = None,
    extras: dict[str, Any] | None = None,
) -> Snapshot:
    """Capture state into a :class:`Snapshot`.

    The capture is not paused: a session mid-turn is saved as it is at that
    moment.  ``hoppers serve`` pauses new turns and waits for running ones
    before it calls this, so its snapshots are consistent.
    """
    from hoppers import __version__

    sections: dict[str, Any] = {}
    if sessions is not None:
        sections["sessions"] = await _export_sessions(sessions)
    store = _memory_store(app, memory)
    if store is not None and hasattr(store, "export_all"):
        sections["memory"] = await _maybe(store.export_all())
    elif memory is not None:
        raise SnapshotError(f"{type(memory).__name__} cannot be snapshotted: it has no export_all()")
    if extras:
        out = {}
        for name, obj in extras.items():
            if not hasattr(obj, "export_all"):
                raise SnapshotError(f"extras[{name!r}] has no export_all()")
            out[name] = await _maybe(obj.export_all())
        sections["extras"] = out
    return Snapshot(sections, hoppers_version=__version__)


async def restore(
    snap: Snapshot,
    app: Any = None,
    *,
    sessions: Any = None,
    memory: Any = None,
    extras: dict[str, Any] | None = None,
    replace: bool = True,
    partial: bool = False,
) -> dict[str, int]:
    """Load *snap* into the targets and return how many items went in.

    With *replace* (the default) each restored section first loses what it
    held, so the result matches the snapshot exactly.  With ``replace=False``
    snapshot items are added over what is there (same session id: the
    snapshot wins).  A section the snapshot has but you gave no target for
    is an error, unless *partial* is true, which skips it.  Run it when no
    turns are in flight.
    """
    sec = snap.sections
    plan: list[tuple[str, Any, Any]] = []  # (label, target, data)
    store = _memory_store(app, memory)
    missing: list[str] = []

    if "sessions" in sec:
        if sessions is None:
            missing.append("sessions")
        else:
            plan.append(("sessions", sessions, sec["sessions"]))
    if "memory" in sec:
        if store is None:
            missing.append("memory")
        else:
            plan.append(("memory", store, sec["memory"]))
    for name, data in sec.get("extras", {}).items():
        if extras is None or name not in extras:
            missing.append(f"extras.{name}")
        else:
            plan.append((f"extras.{name}", extras[name], data))
    if missing and not partial:
        raise SnapshotError(f"snapshot has {', '.join(missing)} but no target was given (pass partial=True to skip)")

    # Validate before touching anything.
    roles = set(getattr(app, "_agents", {}) or {}) if app is not None else None
    for label, target, data in plan:
        if label == "sessions":
            if roles is not None:
                unknown = sorted({d["role"] for d in data} - roles)
                if unknown:
                    raise SnapshotError(f"snapshot has sessions with roles this app lacks: {unknown}")
            for d in data:
                Session.from_dict(d)  # raises if a session is malformed
            if not isinstance(target, dict) and not hasattr(target, "import_all"):
                raise SnapshotError(f"{type(target).__name__} cannot be restored: it has no import_all()")
        elif not hasattr(target, "import_all"):
            raise SnapshotError(f"{label}: {type(target).__name__} has no import_all()")

    done: dict[str, int] = {}
    for label, target, data in plan:
        if label == "sessions" and isinstance(target, dict):
            if replace:
                target.clear()
            for d in data:
                s = Session.from_dict(d)
                s._holder = None
                target[s.id] = s
        else:
            await _maybe(target.import_all(data, replace=replace))
        done[label] = len(data)
    return done
