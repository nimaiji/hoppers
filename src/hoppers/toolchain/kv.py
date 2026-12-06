"""A small key-value store agents can share, for notes and world state."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from hoppers.tools import Tool


class KeyValueStore:
    """In-process key-value store, optionally saved to a JSON file.

    Use it directly from Python, or hand ``store.tools()`` to agents so they
    can pass notes to each other.  Every tool call on one store sees the
    same data, so it works as a shared blackboard between sessions in the
    same process.  (It does not cross processes; with a zmq queue each
    worker would have its own copy.)

    Parameters
    ----------
    path:
        JSON file to load from and save to after every change.
    max_items, max_value_chars:
        Limits that keep a runaway agent from filling memory.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_items: int = 10_000,
        max_value_chars: int = 20_000,
    ) -> None:
        self.path = Path(path) if path else None
        self.max_items = max_items
        self.max_value_chars = max_value_chars
        self.data: dict[str, str] = {}
        if self.path and self.path.exists():
            self.data = {str(k): str(v) for k, v in json.loads(self.path.read_text()).items()}

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".kv-")
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)

    # -- python API -----------------------------------------------------

    def set(self, key: str, value: str) -> None:
        if len(value) > self.max_value_chars:
            raise ValueError(f"value is {len(value)} characters, limit is {self.max_value_chars}")
        if key not in self.data and len(self.data) >= self.max_items:
            raise ValueError(f"store is full ({self.max_items} items)")
        self.data[key] = value
        self._save()

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def delete(self, key: str) -> bool:
        found = self.data.pop(key, None) is not None
        if found:
            self._save()
        return found

    def export_all(self) -> dict[str, str]:
        """A copy of every key and value, for snapshots."""
        return dict(self.data)

    def import_all(self, data: dict[str, str], *, replace: bool = True) -> None:
        """Load keys from a snapshot. With *replace*, drop the existing keys first."""
        merged = {} if replace else dict(self.data)
        merged.update({str(k): str(v) for k, v in data.items()})
        if len(merged) > self.max_items:
            raise ValueError(f"snapshot has {len(merged)} items, limit is {self.max_items}")
        self.data = merged
        self._save()

    def resolve(self, name: str, *, skip: tuple[str, ...] = ("",), sep: str = "\n") -> str:
        """Text for a ``{{kv:name}}`` reference (see :class:`hoppers.Refs`).

        ``name`` is one key, or ``prefix*`` for every key starting with the
        prefix, in sorted order, joined with *sep*.  Values equal to one of
        *skip* (after stripping) are left out of a ``prefix*`` match.  Use
        ``functools.partial(store.resolve, skip=("", "none"))`` to change that.
        """
        if name.endswith("*"):
            prefix = name[:-1]
            keys = sorted(k for k in self.data if k.startswith(prefix))
            if not keys:
                raise KeyError(f"no keys start with {prefix!r}")
            return sep.join(v for k in keys if (v := self.data[k]).strip() not in skip)
        if name not in self.data:
            raise KeyError(f"no value for {name!r}")
        return self.data[name]

    # -- tools ----------------------------------------------------------

    async def kv_set(self, key: str, value: str) -> str:
        """Store a note under a key, replacing any earlier value."""
        self.set(key, value)
        return f"Stored {key!r}"

    async def kv_get(self, key: str) -> str:
        """Read the note stored under a key."""
        v = self.get(key)
        return v if v is not None else f"no value for {key!r}"

    async def kv_list(self, prefix: str = "") -> str:
        """List stored keys, optionally only those starting with a prefix."""
        keys = sorted(k for k in self.data if k.startswith(prefix))
        return "\n".join(keys[:200]) or "no keys"

    async def kv_delete(self, key: str) -> str:
        """Remove a key."""
        return f"Deleted {key!r}" if self.delete(key) else f"no value for {key!r}"

    def tools(self) -> list[Tool]:
        return [Tool(f, name=f.__name__) for f in (self.kv_set, self.kv_get, self.kv_list, self.kv_delete)]
