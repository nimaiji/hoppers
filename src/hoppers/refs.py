"""Output references: let a model point at text instead of retyping it.

Generating text is the slowest thing an agent does: every output token costs
wall-clock time, and a "write the report from these sections" step spends
minutes copying text the program already has.  With references the model
writes ``{{kv:sections/*}}`` and the runtime swaps in the stored text before
the tool runs, so the model only generates what is new.

    refs = hop.Refs()
    refs.register("kv", store.resolve)          # {{kv:key}}  or  {{kv:prefix/*}}
    app = hop.App(agents, tools, refs=refs)

A reference is ``{{scheme:name}}``.  Every string argument of every tool call
is expanded, including nested ones.  An unknown scheme or a name the resolver
rejects makes the tool call fail with a message the model sees, so it can
correct itself.  Text without ``{{`` is returned untouched at no cost.
"""

from __future__ import annotations

import re
from typing import Any, Callable

_REF = re.compile(r"\{\{\s*([A-Za-z_][\w-]*)\s*:\s*([^{}]*?)\s*\}\}")

Resolver = Callable[[str], str]


class RefError(ValueError):
    """A reference could not be expanded."""


class Refs:
    """Registry of reference schemes."""

    def __init__(self, resolvers: dict[str, Resolver] | None = None) -> None:
        self._resolvers: dict[str, Resolver] = dict(resolvers or {})

    def register(self, scheme: str, resolver: Resolver) -> None:
        """Add ``{{scheme:name}}``.  *resolver* maps the name to text and raises on a bad name."""
        self._resolvers[scheme] = resolver

    @property
    def schemes(self) -> list[str]:
        return sorted(self._resolvers)

    def expand(self, value: Any) -> Any:
        """Expand references in a string, or in every string inside a dict or list."""
        if isinstance(value, str):
            return self._expand_text(value) if "{{" in value else value
        if isinstance(value, dict):
            return {k: self.expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.expand(v) for v in value]
        return value

    def _expand_text(self, text: str) -> str:
        def sub(m: re.Match[str]) -> str:
            scheme, name = m.group(1), m.group(2)
            fn = self._resolvers.get(scheme)
            if fn is None:
                raise RefError(
                    f"unknown reference scheme {scheme!r} in {m.group(0)!r}. Known: {self.schemes}."
                )
            try:
                return fn(name)
            except RefError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise RefError(f"cannot expand {m.group(0)!r}: {exc}") from exc

        return _REF.sub(sub, text)
