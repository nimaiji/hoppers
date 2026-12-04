"""OpenAI Chat Completions adapter.

Serves OpenAI itself and every OpenAI-compatible server: vLLM, SGLang,
Ollama, llama.cpp, LM Studio and others (``local``, ``vllm``, ``sglang``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Chunk, Reply, Usage
from hoppers.providers._http import HTTPTransport, ProviderError, loads_args

if TYPE_CHECKING:
    from hoppers.tools import Tool

OPENAI_BASE_URL = "https://api.openai.com/v1"


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class OpenAIChat(ChatModel):
    """Chat model on the OpenAI Chat Completions API.

    Parameters
    ----------
    model:
        Model identifier.
    api_key:
        Bearer token.  Optional for local servers.
    base_url:
        API root, ending in ``/v1``.  Defaults to OpenAI.
    timeout:
        Seconds per request.  Default ``120``.
    max_retries:
        Retries on rate limits, overload, and connection errors.  Default ``2``.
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
    stream_usage:
        Ask for token usage at the end of a stream (``stream_options``).
        Default ``True``.  Turn it off for a server that rejects the option.
    **params:
        Sent in the request body as-is (``temperature``, ``max_tokens``,
        ``top_p``, ``stop``, ``seed``, ...).
    """

    provider = "openai"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        name: str | None = None,
        timeout: float | None = 120.0,
        max_retries: int = 2,
        max_concurrency: int | None = 64,
        connections_per_pool: int | None = 4,
        connect_retries: int = 6,
        stream_usage: bool = True,
        **params: Any,
    ) -> None:
        super().__init__(model, name=name, **params)
        self.base_url = base_url
        self.stream_usage = stream_usage
        self._http = HTTPTransport(
            self.name,
            base_url,
            _headers(api_key),
            timeout=timeout,
            max_retries=max_retries,
            max_concurrency=max_concurrency,
            connections_per_pool=connections_per_pool,
            connect_retries=connect_retries,
            requests_per_minute=self.requests_per_minute,
            tokens_per_minute=self.tokens_per_minute,
        )

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    def _body(self, prompt: Prompt, tools: Sequence[Tool], stream: bool) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": s} for s in prompt.system
        ]
        messages.extend(_to_wire(m) for m in prompt.messages)
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        key = self._cache_key_value()
        if key is not None:
            body["prompt_cache_key"] = key
        body.update(self.params)
        if stream:
            body["stream"] = True
            if self.stream_usage:
                body["stream_options"] = {"include_usage": True}
        return body

    # ------------------------------------------------------------------
    # Calls
    # ------------------------------------------------------------------

    async def complete(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> Reply:
        data = await self._http.post_json(
            "/chat/completions",
            self._body(Prompt.of(prompt), tools, stream=False),
            headers=self._call_headers(),
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(self.name, None, f"no choices in reply: {data!r}")
        msg = choices[0].get("message") or {}
        calls = [
            ToolCall(
                name=tc["function"]["name"],
                args=loads_args(tc["function"].get("arguments")),
                id=tc.get("id") or None,
            )
            for tc in msg.get("tool_calls") or []
        ]
        return Reply(
            message=Message(
                author="agent", content=msg.get("content") or "", tool_calls=calls
            ),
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
        calls: dict[int, dict[str, Any]] = {}
        usage = Usage()
        last: Any = None

        async for _event, data in self._http.stream_sse(
            "/chat/completions", body, headers=self._call_headers()
        ):
            if data == "[DONE]":
                # Read on to the end of the body instead of breaking out, so
                # the connection goes back to the pool and is reused.
                continue
            payload = json.loads(data)
            last = payload
            if "error" in payload:
                raise ProviderError(self.name, None, json.dumps(payload["error"]))
            if payload.get("usage"):
                usage = _usage(payload["usage"])
            for choice in payload.get("choices") or []:
                delta = choice.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(
                        tc.get("index", len(calls)), {"id": None, "name": "", "args": ""}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]
                piece = delta.get("content")
                if piece:
                    text.append(piece)
                    yield Chunk(text=piece)

        tool_calls = [
            ToolCall(name=c["name"], args=loads_args(c["args"]), id=c["id"])
            for _i, c in sorted(calls.items())
        ]
        yield Chunk(
            reply=Reply(
                message=Message(
                    author="agent", content="".join(text), tool_calls=tool_calls
                ),
                usage=usage,
                raw=last,
            )
        )

    async def aclose(self) -> None:
        await self._http.aclose()


# ---------------------------------------------------------------------------
# Wire conversion
# ---------------------------------------------------------------------------


def _to_wire(m: Message) -> dict[str, Any]:
    if m.author == "user":
        return {"role": "user", "content": m.content}
    if m.author == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content}
    out: dict[str, Any] = {"role": "assistant", "content": m.content or None}
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id or f"call_{i}",
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
            }
            for i, tc in enumerate(m.tool_calls)
        ]
    elif out["content"] is None:
        out["content"] = ""
    return out


def _usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    details = raw.get("prompt_tokens_details") or {}
    return Usage(
        prompt_tokens=raw.get("prompt_tokens"),
        cached_tokens=details.get("cached_tokens"),
        output_tokens=raw.get("completion_tokens"),
    )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class OpenAIEmbedder:
    """Embedder on the OpenAI ``/embeddings`` API (or a compatible server)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        timeout: float | None = 60.0,
        max_retries: int = 2,
        **params: Any,
    ) -> None:
        self.model = model
        self.params = params
        self._http = HTTPTransport(
            "embeddings", base_url, _headers(api_key), timeout=timeout, max_retries=max_retries
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        data = await self._http.post_json(
            "/embeddings", {"model": self.model, "input": list(texts), **self.params}
        )
        rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
        return [list(r["embedding"]) for r in rows]

    async def aclose(self) -> None:
        await self._http.aclose()
