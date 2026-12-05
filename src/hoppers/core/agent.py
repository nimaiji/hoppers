"""Agent wrapper: holds instructions, an LLM connection, and a KV cache handle."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from hoppers.llm import ChatModel

#: Eviction rule applied by inference engines that honour it:
#: drop the *newest* parts of a prompt before the oldest, so shared
#: prefixes survive across evictions.
_EVICTION_RULE = "newest-first"


@dataclass
class CacheHandle:
    """Handle to a KV-cache slot on the inference engine.

    The agent does not store token tensors; it stores only the
    metadata the engine needs to find or evict its cache entries.

    Attributes
    ----------
    namespace:
        A unique key or namespace identifying this agent's cache region.
        Defaults to a string derived from the agent's object identity.
    prefixes:
        Prompt prefixes the engine should keep warm (e.g. shared system
        prompts).  Empty by default.
    budget:
        Maximum token count the engine may hold for this agent.
        ``None`` means no explicit limit.
    eviction_rule:
        Always ``"newest-first"``: drop the newest parts of the prompt
        before the oldest so shared prefixes survive.
    """

    namespace: str
    prefixes: list[str] = field(default_factory=list)
    budget: int | None = None
    eviction_rule: str = _EVICTION_RULE


class Agent:
    """An agent wrapper.

    Holds three things only: instructions (role), an LLM connection,
    and a KV cache handle.  It does not hold a queue, tools, or memory.
    Generating a response is a runtime step, not an agent method.

    Parameters
    ----------
    instructions:
        The role string for this agent (role and instructions are the
        same field).
    llm:
        A :class:`~hoppers.llm.ChatModel` from :func:`hoppers.connect_llm`.  Stored
        as-is; never copied.  Several agents may share one connection.
    cache_namespace:
        Override the cache namespace.  Defaults to
        ``f"agent-{id(self):x}"``.
    cache_prefixes:
        Prompt prefixes to keep warm.  Defaults to ``[]``.
    cache_budget:
        Token budget for this agent's cache.  Defaults to ``None``.
    final_tools:
        Names of tools that finish the turn.  When a model reply calls one of
        them and every call in that reply succeeds, the turn ends right after
        the tools run, with the tool's output as the response.  This skips the
        last model call that would only say "done", which saves one round trip
        and its tokens per turn.  Defaults to none.
    """

    def __init__(
        self,
        instructions: str,
        *,
        llm: ChatModel,
        cache_namespace: str | None = None,
        cache_prefixes: list[str] | None = None,
        cache_budget: int | None = None,
        final_tools: Sequence[str] = (),
    ) -> None:
        self.final_tools: frozenset[str] = frozenset(final_tools)
        self.instructions: str = instructions
        self.llm: ChatModel = llm
        self.cache: CacheHandle = CacheHandle(
            namespace=cache_namespace if cache_namespace is not None else f"agent-{id(self):x}",
            prefixes=cache_prefixes if cache_prefixes is not None else [],
            budget=cache_budget,
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Agent(instructions={self.instructions!r:.40}, "
            f"cache_namespace={self.cache.namespace!r})"
        )
