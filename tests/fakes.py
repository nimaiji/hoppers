"""Test doubles for Hoppers runtime tests."""

from __future__ import annotations

import math
import zlib
from typing import Any, Sequence

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Reply, Usage


def ai(
    content: str = "",
    tool_calls: Sequence[dict[str, Any] | ToolCall] = (),
    *,
    prompt_tokens: int | None = None,
    cached_tokens: int | None = None,
) -> Reply:
    """Build a scripted model reply.

    *tool_calls* may be ``ToolCall`` objects or dicts with ``name``,
    ``args`` and optionally ``id``.
    """
    calls = [
        tc
        if isinstance(tc, ToolCall)
        else ToolCall(name=tc["name"], args=dict(tc.get("args") or {}), id=tc.get("id"))
        for tc in tool_calls
    ]
    return Reply(
        message=Message(author="agent", content=content, tool_calls=calls),
        usage=Usage(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens),
    )


class FakeChatModel(ChatModel):
    """A scripted chat model that returns pre-built replies.

    Each call pops the next reply from ``responses``.  Every call's
    :class:`Prompt` is appended to ``calls`` and the tools it was offered to
    ``tools_seen``.  Each ``batch`` call appends its size to ``batch_sizes``.
    """

    provider = "fake"

    def __init__(self, responses: Sequence[Reply] = ()) -> None:
        super().__init__("fake-model")
        self.responses: list[Reply] = list(responses)
        self.calls: list[Prompt] = []
        self.tools_seen: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self._index = 0

    def _next(self, prompt: Any, tools: Sequence[Any]) -> Reply:
        self.calls.append(Prompt.of(prompt))
        self.tools_seen.append([t.name for t in tools])
        if self._index >= len(self.responses):
            raise RuntimeError(
                f"FakeChatModel exhausted: {len(self.responses)} responses scripted, "
                f"call #{self._index + 1} requested."
            )
        reply = self.responses[self._index]
        self._index += 1
        # A fresh Message per call, so history never shares one object.
        return Reply(
            message=Message(
                author="agent",
                content=reply.content,
                tool_calls=list(reply.tool_calls),
            ),
            usage=reply.usage,
        )

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        return self._next(prompt, tools)

    async def batch(self, prompts: Sequence[Any], tools: Sequence[Any] = ()) -> list[Any]:
        """Run the scripted replies in input order and record the batch size."""
        self.batch_sizes.append(len(prompts))
        outputs: list[Any] = []
        for p in prompts:
            try:
                outputs.append(self._next(p, tools))
            except Exception as exc:  # noqa: BLE001
                outputs.append(exc)
        return outputs


class HashEmbedder:
    """Deterministic bag-of-words embedder for memory tests."""

    def __init__(self, size: int = 64) -> None:
        self.size = size

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.size
            for word in text.lower().split():
                vec[zlib.crc32(word.strip(".,!?'").encode()) % self.size] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out
