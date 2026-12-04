"""Anthropic Messages API adapter."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Chunk, Reply, Usage
from hoppers.providers._http import HTTPTransport, ProviderError, loads_args

if TYPE_CHECKING:
    from hoppers.tools import Tool

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 4096


class AnthropicChat(ChatModel):
    """Chat model on the Anthropic Messages API.

    Parameters
    ----------
    model:
        Model identifier.
    api_key:
        Anthropic API key.
    base_url:
        API root.  Defaults to ``https://api.anthropic.com/v1``.
    max_tokens:
        Output limit, which this API requires.  Default ``4096``.
    cache_prompt:
        Mark the end of the system sections with ``cache_control`` so the
        stable prefix is read from Anthropic's prompt cache.  Default
        ``False``; cache writes are billed above normal input.
    cache_history:
        Also mark the end of the conversation with ``cache_control``: a
        rolling breakpoint, so the next step or turn of the same session
        reads the whole history so far from the cache.  Default ``False``.
    timeout, max_retries:
        As for :class:`~hoppers.providers.openai.OpenAIChat`.
    max_concurrency:
        Requests in flight at once on this connection; the rest wait.
        ``None`` for no cap.  Default ``64``.
    connections_per_pool:
        Connections per httpx pool; requests rotate over several small
        pools, which keeps httpx's per-request cost flat at high
        concurrency.  ``None`` for one pool.  Default ``4``.
    connect_retries:
        Extra retries when a connection cannot be opened (the request was
        never sent, so this is safe).  Default ``6``.
    **params:
        Sent in the request body (``temperature``, ``top_p``, ``top_k``, ...).
        ``stop`` is sent as ``stop_sequences``.
    """

    provider = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = ANTHROPIC_BASE_URL,
        name: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache_prompt: bool = False,
        cache_history: bool = False,
        timeout: float | None = 120.0,
        max_retries: int = 2,
        max_concurrency: int | None = 64,
        connections_per_pool: int | None = 4,
        connect_retries: int = 6,
        **params: Any,
    ) -> None:
        if "stop" in params:
            params["stop_sequences"] = params.pop("stop")
        super().__init__(model, name=name, max_tokens=max_tokens, **params)
        self.cache_prompt = cache_prompt
        self.cache_history = cache_history
        self._http = HTTPTransport(
            self.name,
            base_url,
            {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
            timeout=timeout,
            max_retries=max_retries,
            max_concurrency=max_concurrency,
            connections_per_pool=connections_per_pool,
            connect_retries=connect_retries,
            requests_per_minute=self.requests_per_minute,
            tokens_per_minute=self.tokens_per_minute,
        )

    # ------------------------------------------------------------------

    def _body(self, prompt: Prompt, tools: Sequence[Tool], stream: bool) -> dict[str, Any]:
        messages = _to_wire(prompt.messages)
        if self.cache_history and messages and messages[-1]["content"]:
            last_block = dict(messages[-1]["content"][-1])
            last_block["cache_control"] = {"type": "ephemeral"}
            messages[-1]["content"][-1] = last_block
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if prompt.system:
            blocks: list[dict[str, Any]] = [
                {"type": "text", "text": s} for s in prompt.system
            ]
            if self.cache_prompt:
                blocks[-1]["cache_control"] = {"type": "ephemeral"}
            body["system"] = blocks
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        body.update(self.params)
        if stream:
            body["stream"] = True
        return body

    async def complete(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> Reply:
        data = await self._http.post_json(
            "/messages",
            self._body(Prompt.of(prompt), tools, stream=False),
            headers=self._call_headers(),
        )
        text: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(name=block["name"], args=block.get("input") or {}, id=block.get("id"))
                )
        return Reply(
            message=Message(author="agent", content="".join(text), tool_calls=calls),
            usage=_usage(data.get("usage")),
            raw=data,
        )

    async def stream(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> AsyncIterator[Chunk]:
        body = self._body(Prompt.of(prompt), tools, stream=True)
        text: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        usage_raw: dict[str, Any] = {}
        last: Any = None

        async for event, data in self._http.stream_sse(
            "/messages", body, headers=self._call_headers()
        ):
            payload = json.loads(data)
            last = payload
            kind = payload.get("type", event)
            if kind == "message_start":
                usage_raw.update((payload.get("message") or {}).get("usage") or {})
            elif kind == "content_block_start":
                block = payload.get("content_block") or {}
                if block.get("type") == "tool_use":
                    blocks[payload["index"]] = {
                        "id": block.get("id"),
                        "name": block.get("name", ""),
                        "json": "",
                    }
            elif kind == "content_block_delta":
                delta = payload.get("delta") or {}
                if delta.get("type") == "text_delta":
                    piece = delta.get("text", "")
                    if piece:
                        text.append(piece)
                        yield Chunk(text=piece)
                elif delta.get("type") == "input_json_delta":
                    slot = blocks.get(payload["index"])
                    if slot is not None:
                        slot["json"] += delta.get("partial_json", "")
            elif kind == "message_delta":
                usage_raw.update(payload.get("usage") or {})
            elif kind == "error":
                raise ProviderError(self.name, None, json.dumps(payload.get("error")))

        calls = [
            ToolCall(name=b["name"], args=loads_args(b["json"]), id=b["id"])
            for _i, b in sorted(blocks.items())
        ]
        yield Chunk(
            reply=Reply(
                message=Message(author="agent", content="".join(text), tool_calls=calls),
                usage=_usage(usage_raw),
                raw=last,
            )
        )

    async def aclose(self) -> None:
        await self._http.aclose()


# ---------------------------------------------------------------------------
# Wire conversion
# ---------------------------------------------------------------------------


def _to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Map history to Anthropic turns, merging consecutive same-role turns.

    Tool results travel as ``tool_result`` blocks in a user turn, so several
    results (and a following user message) join one turn.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.author == "user":
            role, blocks = "user", [{"type": "text", "text": m.content}] if m.content else []
        elif m.author == "tool":
            role = "user"
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content,
                    "is_error": m.failed,
                }
            ]
        else:
            role = "assistant"
            blocks = [{"type": "text", "text": m.content}] if m.content else []
            blocks.extend(
                {"type": "tool_use", "id": tc.id or f"toolu_{i}", "name": tc.name, "input": tc.args}
                for i, tc in enumerate(m.tool_calls)
            )
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    return out


def _usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    base = raw.get("input_tokens")
    read = raw.get("cache_read_input_tokens")
    written = raw.get("cache_creation_input_tokens")
    prompt = None if base is None else base + (read or 0) + (written or 0)
    return Usage(prompt_tokens=prompt, cached_tokens=read, output_tokens=raw.get("output_tokens"))
