"""Google Gemini API (Generative Language API) adapter."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence

from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.llm import ChatModel, Chunk, Reply, Usage
from hoppers.providers._http import HTTPTransport, ProviderError

if TYPE_CHECKING:
    from hoppers.tools import Tool

GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Ids Hoppers made up because Gemini sent none; never sent back to Gemini.
_LOCAL_ID = "hop_"

# Hoppers name -> generationConfig name.
_CONFIG_NAMES = {
    "temperature": "temperature",
    "max_tokens": "maxOutputTokens",
    "top_p": "topP",
    "top_k": "topK",
    "stop": "stopSequences",
    "seed": "seed",
}


class GoogleChat(ChatModel):
    """Chat model on the Gemini ``generateContent`` API.

    Parameters
    ----------
    model:
        Model identifier, e.g. ``"gemini-2.5-flash"``.
    api_key:
        Gemini API key.
    base_url:
        API root.  Defaults to ``.../v1beta``.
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
        ``temperature``, ``max_tokens``, ``top_p``, ``top_k``, ``stop`` and
        ``seed`` map to ``generationConfig``.  Other keys are added to
        ``generationConfig`` unchanged (use Gemini's camelCase names).
    """

    provider = "google"

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = GOOGLE_BASE_URL,
        name: str | None = None,
        timeout: float | None = 120.0,
        max_retries: int = 2,
        max_concurrency: int | None = 64,
        connections_per_pool: int | None = 4,
        connect_retries: int = 6,
        **params: Any,
    ) -> None:
        super().__init__(model, name=name, **params)
        self._http = HTTPTransport(
            self.name,
            base_url,
            {"Content-Type": "application/json", "x-goog-api-key": api_key},
            timeout=timeout,
            max_retries=max_retries,
            max_concurrency=max_concurrency,
            connections_per_pool=connections_per_pool,
            connect_retries=connect_retries,
            requests_per_minute=self.requests_per_minute,
            tokens_per_minute=self.tokens_per_minute,
        )

    # ------------------------------------------------------------------

    def _body(self, prompt: Prompt, tools: Sequence[Tool]) -> dict[str, Any]:
        body: dict[str, Any] = {"contents": _to_wire(prompt.messages)}
        if prompt.system:
            body["systemInstruction"] = {"parts": [{"text": s} for s in prompt.system]}
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parametersJsonSchema": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]
        config = {_CONFIG_NAMES.get(k, k): v for k, v in self.params.items()}
        if isinstance(config.get("stopSequences"), str):
            config["stopSequences"] = [config["stopSequences"]]
        if config:
            body["generationConfig"] = config
        return body

    def _path(self, method: str) -> str:
        return f"/models/{self.model}:{method}"

    async def complete(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> Reply:
        data = await self._http.post_json(
            self._path("generateContent"),
            self._body(Prompt.of(prompt), tools),
            headers=self._call_headers(),
        )
        acc = _Accumulator()
        acc.add(data)
        return acc.reply(data)

    async def stream(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> AsyncIterator[Chunk]:
        acc = _Accumulator()
        last: Any = None
        async for _event, data in self._http.stream_sse(
            self._path("streamGenerateContent"),
            self._body(Prompt.of(prompt), tools),
            params={"alt": "sse"},
            headers=self._call_headers(),
        ):
            payload = json.loads(data)
            last = payload
            if "error" in payload:
                raise ProviderError(self.name, None, json.dumps(payload["error"]))
            piece = acc.add(payload)
            if piece:
                yield Chunk(text=piece)
        yield Chunk(reply=acc.reply(last))

    async def aclose(self) -> None:
        await self._http.aclose()


class _Accumulator:
    """Collects text, function calls and usage from one or more responses."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.calls: list[ToolCall] = []
        self.usage = Usage()

    def add(self, data: dict[str, Any]) -> str:
        new: list[str] = []
        candidates = data.get("candidates") or []
        if candidates:
            for part in (candidates[0].get("content") or {}).get("parts") or []:
                if "functionCall" in part:
                    fc = part["functionCall"]
                    meta = {}
                    if part.get("thoughtSignature"):
                        meta["thought_signature"] = part["thoughtSignature"]
                    self.calls.append(
                        ToolCall(
                            name=fc.get("name", ""),
                            args=fc.get("args") or {},
                            id=fc.get("id") or f"{_LOCAL_ID}{uuid.uuid4().hex[:12]}",
                            meta=meta,
                        )
                    )
                elif "text" in part and not part.get("thought"):
                    new.append(part["text"])
        if data.get("usageMetadata"):
            u = data["usageMetadata"]
            self.usage = Usage(
                prompt_tokens=u.get("promptTokenCount"),
                cached_tokens=u.get("cachedContentTokenCount"),
                output_tokens=u.get("candidatesTokenCount"),
            )
        piece = "".join(new)
        if piece:
            self.text.append(piece)
        return piece

    def reply(self, raw: Any) -> Reply:
        if raw is not None and not raw.get("candidates") and raw.get("promptFeedback"):
            raise ProviderError(
                "google", None, f"prompt blocked: {json.dumps(raw['promptFeedback'])}"
            )
        return Reply(
            message=Message(author="agent", content="".join(self.text), tool_calls=self.calls),
            usage=self.usage,
            raw=raw,
        )


# ---------------------------------------------------------------------------
# Wire conversion
# ---------------------------------------------------------------------------


def _to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Map history to Gemini contents, merging consecutive same-role turns."""
    names: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for m in messages:
        parts: list[dict[str, Any]]
        if m.author == "user":
            role, parts = "user", [{"text": m.content}] if m.content else []
        elif m.author == "tool":
            role = "user"
            response: dict[str, Any] = {
                "name": names.get(m.tool_call_id or "", ""),
                "response": {"error" if m.failed else "result": m.content},
            }
            if m.tool_call_id and not m.tool_call_id.startswith(_LOCAL_ID):
                response["id"] = m.tool_call_id
            parts = [{"functionResponse": response}]
        else:
            role = "model"
            parts = [{"text": m.content}] if m.content else []
            for tc in m.tool_calls:
                if tc.id:
                    names[tc.id] = tc.name
                call: dict[str, Any] = {"name": tc.name, "args": tc.args}
                if tc.id and not tc.id.startswith(_LOCAL_ID):
                    call["id"] = tc.id
                part: dict[str, Any] = {"functionCall": call}
                if tc.meta.get("thought_signature"):
                    part["thoughtSignature"] = tc.meta["thought_signature"]
                parts.append(part)
        if not parts:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["parts"].extend(parts)
        else:
            out.append({"role": role, "parts": parts})
    return out
