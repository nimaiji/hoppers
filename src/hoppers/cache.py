"""Response cache: reuse model replies for prompts that were already sent.

For research runs that send the same prompt more than once (re-runs, retries
of a whole pipeline, items that share a question), a cached reply costs no
tokens and no wait.  Wrap any connection::

    llm = hop.CachedChatModel(hop.connect_llm("openai", model=..., api_key=...))

Only use it where the same prompt should give the same answer, for example
with ``temperature=0``.  Game NPCs usually want fresh replies.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence

from hoppers.core.message import Message, Prompt
from hoppers.llm import ChatModel, Chunk, Reply

if TYPE_CHECKING:
    from hoppers.tools import Tool


def prompt_key(model: ChatModel, prompt: Prompt, tools: Sequence[Tool]) -> str:
    """A hash of everything that decides the reply: model, settings, prompt, tools.

    Message timestamps are left out, so the same conversation sent twice
    maps to the same key.
    """
    data = {
        "provider": model.provider,
        "model": model.model,
        "params": model.params,
        "system": prompt.system,
        "messages": [
            {
                "author": m.author,
                "content": m.content,
                "tool_calls": [tc.to_dict() for tc in m.tool_calls],
                "tool_call_id": m.tool_call_id,
                "failed": m.failed,
            }
            for m in prompt.messages
        ],
        "tools": [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in tools
        ],
    }
    raw = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _fresh(reply: Reply) -> Reply:
    """A copy whose message is a new object, so histories never share one."""
    msg = reply.message
    return Reply(
        message=Message(
            author=msg.author,
            content=msg.content,
            tool_calls=copy.deepcopy(msg.tool_calls),
        ),
        usage=copy.copy(reply.usage),
        raw=reply.raw,
    )


class CachedChatModel(ChatModel):
    """Wraps a :class:`ChatModel` and answers repeated prompts from memory.

    Identical prompts that are in flight at the same moment share one call.
    The cache is an in-process LRU of ``maxsize`` replies.

    Parameters
    ----------
    inner:
        The connection to wrap.  Its settings, rate limits and cache-key
        options all still apply.
    maxsize:
        Most replies kept.  The least recently used is dropped first.
        Default ``10_000``.
    """

    def __init__(self, inner: ChatModel, *, maxsize: int = 10_000) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1.")
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.name = inner.name
        self.params = inner.params
        self.requests_per_minute = inner.requests_per_minute
        self.tokens_per_minute = inner.tokens_per_minute
        self.cache_key = inner.cache_key
        self.affinity_header = inner.affinity_header
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self._store: OrderedDict[str, Reply] = OrderedDict()
        self._pending: dict[str, asyncio.Future[Reply]] = {}

    def _get(self, key: str) -> Reply | None:
        reply = self._store.get(key)
        if reply is not None:
            self._store.move_to_end(key)
        return reply

    def _put(self, key: str, reply: Reply) -> None:
        self._store[key] = reply
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        """Forget every cached reply."""
        self._store.clear()

    async def complete(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> Reply:
        p = Prompt.of(prompt)
        key = prompt_key(self.inner, p, tools)
        cached = self._get(key)
        if cached is not None:
            self.hits += 1
            return _fresh(cached)
        pending = self._pending.get(key)
        if pending is not None:
            self.hits += 1
            return _fresh(await asyncio.shield(pending))
        self.misses += 1
        fut: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self._pending[key] = fut
        try:
            reply = await self.inner.complete(p, tools)
        except BaseException as exc:
            if not fut.done():
                if isinstance(exc, asyncio.CancelledError):
                    fut.cancel()
                else:
                    fut.set_exception(exc)
                    fut.exception()  # mark retrieved; waiters re-raise it
            raise
        finally:
            self._pending.pop(key, None)
        self._put(key, reply)
        if not fut.done():
            fut.set_result(reply)
        return _fresh(reply)

    async def stream(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> AsyncIterator[Chunk]:
        """A cached reply arrives as one chunk; a new one streams as usual."""
        p = Prompt.of(prompt)
        key = prompt_key(self.inner, p, tools)
        cached = self._get(key)
        if cached is not None:
            self.hits += 1
            reply = _fresh(cached)
            yield Chunk(text=reply.content, reply=reply)
            return
        self.misses += 1
        final: Reply | None = None
        async for chunk in self.inner.stream(p, tools):
            if chunk.reply is not None:
                final = chunk.reply
            yield chunk
        if final is not None:
            self._put(key, final)

    async def batch(
        self,
        prompts: Sequence[Prompt | str | Sequence[Message]],
        tools: Sequence[Tool] = (),
    ) -> list[Reply | BaseException]:
        return list(
            await asyncio.gather(
                *[self.complete(p, tools) for p in prompts], return_exceptions=True
            )
        )

    async def aclose(self) -> None:
        await self.inner.aclose()

    def __repr__(self) -> str:  # pragma: no cover
        return f"CachedChatModel({self.inner!r}, size={len(self._store)})"
