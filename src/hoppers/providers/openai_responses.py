"""OpenAI Responses API adapter.

Use it for OpenAI reasoning models that must call tools: on Chat Completions
some of them refuse function tools together with ``reasoning_effort``.

    llm = hop.connect_llm("openai", model="...", api_key=key, api="responses",
                          reasoning_effort="high")

Each reply's output items (reasoning, function calls) are kept on the first
tool call's ``meta`` and sent back verbatim on the next call, as the API
requires for reasoning models.  Responses are stored on OpenAI's side by
default (``store``), which is what lets those items be referenced again.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Sequence

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Reply, Usage
from hoppers.providers._http import HTTPTransport, ProviderError, loads_args
from hoppers.providers.openai import OPENAI_BASE_URL, _headers

if TYPE_CHECKING:
    from hoppers.tools import Tool

_ITEMS = "responses_items"


class OpenAIResponses(ChatModel):
    """Chat model on the OpenAI ``/responses`` API.

    Parameters
    ----------
    model, api_key, base_url, name, timeout, max_retries, max_concurrency:
        As for :class:`~hoppers.providers.openai.OpenAIChat`.
    reasoning_effort:
        Sent as ``reasoning.effort`` (for example ``"low"``, ``"medium"``, ``"high"``).
    **params:
        Sent in the request body as-is (``max_output_tokens``, ``store``, ...).
    """

    provider = "openai"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        name: str | None = None,
        timeout: float | None = 300.0,
        max_retries: int = 2,
        max_concurrency: int | None = 64,
        connections_per_pool: int | None = 4,
        connect_retries: int = 6,
        reasoning_effort: str | None = None,
        **params: Any,
    ) -> None:
        super().__init__(model, name=name, **params)
        self.reasoning_effort = reasoning_effort
        self._http = HTTPTransport(
            self.name, base_url, _headers(api_key), timeout=timeout, max_retries=max_retries,
            max_concurrency=max_concurrency, connections_per_pool=connections_per_pool,
            connect_retries=connect_retries, requests_per_minute=self.requests_per_minute,
            tokens_per_minute=self.tokens_per_minute,
        )

    def _body(self, prompt: Prompt, tools: Sequence[Tool]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "input": _to_input(prompt.messages)}
        if prompt.system:
            body["instructions"] = "\n\n".join(prompt.system)
        if tools:
            body["tools"] = [
                {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools
            ]
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        key = self._cache_key_value()
        if key is not None:
            body["prompt_cache_key"] = key
        params = dict(self.params)
        if "max_tokens" in params:  # the chat name; Responses calls it max_output_tokens
            params.setdefault("max_output_tokens", params.pop("max_tokens"))
        body.update(params)
        return body

    async def complete(self, prompt: Prompt | str | Sequence[Message], tools: Sequence[Tool] = ()) -> Reply:
        data = await self._http.post_json(
            "/responses", self._body(Prompt.of(prompt), tools), headers=self._call_headers()
        )
        if data.get("error"):
            raise ProviderError(self.name, None, json.dumps(data["error"]))
        if data.get("status") == "failed":
            raise ProviderError(self.name, None, f"response failed: {data!r}")
        return _reply(data)

    async def aclose(self) -> None:
        await self._http.aclose()


def _reply(data: dict[str, Any]) -> Reply:
    items = list(data.get("output") or [])
    text: list[str] = []
    calls: list[ToolCall] = []
    for it in items:
        kind = it.get("type")
        if kind == "message":
            for part in it.get("content") or []:
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    text.append(part["text"])
        elif kind == "function_call":
            calls.append(ToolCall(name=it.get("name", ""), args=loads_args(it.get("arguments")),
                                  id=it.get("call_id") or it.get("id")))
    if calls:
        # Everything the model produced this step goes back next time, in order.
        calls[0].meta[_ITEMS] = items
    return Reply(message=Message(author="agent", content="".join(text), tool_calls=calls),
                 usage=_usage(data.get("usage")), raw=data)


def _to_input(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.author == "user":
            out.append({"role": "user", "content": m.content})
        elif m.author == "tool":
            out.append({"type": "function_call_output", "call_id": m.tool_call_id or "", "output": m.content})
        elif m.tool_calls:
            saved = m.tool_calls[0].meta.get(_ITEMS)
            if saved:
                out.extend(saved)
                continue
            if m.content:
                out.append({"role": "assistant", "content": m.content})
            for i, tc in enumerate(m.tool_calls):
                out.append({"type": "function_call", "call_id": tc.id or f"call_{i}", "name": tc.name,
                            "arguments": json.dumps(tc.args)})
        else:
            out.append({"role": "assistant", "content": m.content or ""})
    return out


def _usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    details = raw.get("input_tokens_details") or {}
    return Usage(prompt_tokens=raw.get("input_tokens"), cached_tokens=details.get("cached_tokens"),
                 output_tokens=raw.get("output_tokens"))
