"""LLM pillar: Hoppers' own chat-model interface and the connection factory.

A connection is a :class:`ChatModel`.  It is created once with
:func:`connect_llm` and handed to as many agents as need it.  Each provider
has a small adapter in :mod:`hoppers.providers` that speaks that provider's
HTTP API directly.
"""

from __future__ import annotations

import asyncio
import contextlib
from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterator, Literal, Sequence

from hoppers.core.message import Message, Prompt, ToolCall

if TYPE_CHECKING:
    from hoppers.memory import Embedder
    from hoppers.tools import Tool

_KNOWN: tuple[str, ...] = (
    "openai",
    "anthropic",
    "google",
    "local",
    "vllm",
    "sglang",
)

# Defaults match the OpenAI-compatible servers those engines launch.
_VLLM_BASE_URL = "http://localhost:8000/v1"
_SGLANG_BASE_URL = "http://localhost:30000/v1"


# ---------------------------------------------------------------------------
# Reply types
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """Token counts for one model call.

    Any field is ``None`` when the provider did not report it.

    Attributes
    ----------
    prompt_tokens:
        All input tokens, cached ones included.
    cached_tokens:
        Input tokens read from the provider's prompt cache.
    output_tokens:
        Generated tokens.
    """

    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class Reply:
    """A complete model reply.

    Attributes
    ----------
    message:
        The reply as an agent :class:`~hoppers.core.message.Message`.
    usage:
        Token counts for the call.
    raw:
        The provider's last response object (parsed JSON), for debugging.
    """

    message: Message
    usage: Usage = field(default_factory=Usage)
    raw: Any = None

    @property
    def content(self) -> str:
        return self.message.content

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls

    @classmethod
    def text(
        cls,
        content: str,
        tool_calls: Sequence[ToolCall] = (),
        usage: Usage | None = None,
    ) -> Reply:
        """Build a reply from text and optional tool calls (handy in tests)."""
        return cls(
            message=Message(
                author="agent", content=content, tool_calls=list(tool_calls)
            ),
            usage=usage if usage is not None else Usage(),
        )


@dataclass
class Chunk:
    """One piece of a streamed reply.

    ``text`` is the newly generated text, possibly empty.  The final chunk
    of a stream carries the whole :class:`Reply` in ``reply``.
    """

    text: str = ""
    reply: Reply | None = None


# ---------------------------------------------------------------------------
# Call context: which session a model call is for
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallContext:
    """The session and role a model call is made for.

    The runtime sets it around each call, so adapters can send a per-session
    cache key or affinity header without changing the call signature.
    """

    session_id: str | None = None
    role: str | None = None


_CALL: ContextVar[CallContext | None] = ContextVar("hoppers_call", default=None)


def current_call() -> CallContext | None:
    """The :class:`CallContext` of the model call running now, if any."""
    return _CALL.get()


@contextlib.contextmanager
def calling(session_id: str | None, role: str | None) -> Iterator[CallContext]:
    """Mark the model calls made inside this block as being for *session_id*."""
    ctx = CallContext(session_id=session_id, role=role)
    token = _CALL.set(ctx)
    try:
        yield ctx
    finally:
        _CALL.reset(token)


CacheKey = Literal["session", "role"]


# ---------------------------------------------------------------------------
# ChatModel
# ---------------------------------------------------------------------------


class ChatModel(ABC):
    """A connection to one chat model.

    Subclasses implement :meth:`complete`, and usually :meth:`stream`.
    The connection is shared: several agents may hold the same object.

    Parameters
    ----------
    model:
        The provider's model identifier.
    name:
        A label for this connection (defaults to the provider name).
    requests_per_minute, tokens_per_minute:
        Rate limits for this connection, enforced with token buckets before
        each request.  ``None`` (default) for no limit.  Tokens are
        estimated from the request size.
    cache_key:
        ``"session"`` or ``"role"`` sends a prompt cache key with each call
        (OpenAI ``prompt_cache_key``), so requests that share a prefix land
        on the same cache.  ``None`` (default) sends none.
    affinity_header:
        Header name, for example ``"x-session-id"``, that carries
        ``"<role>:<session id>"`` on each call.  A cache-aware router in
        front of several vLLM or SGLang replicas can use it to send a
        session to the replica that already holds its prefix.  ``None``
        (default) sends none.
    **params:
        Generation settings such as ``temperature`` or ``max_tokens``.
        Each adapter maps them onto its provider's request body.
    """

    provider: str = "chat"

    def __init__(
        self,
        model: str,
        *,
        name: str | None = None,
        requests_per_minute: float | None = None,
        tokens_per_minute: float | None = None,
        cache_key: CacheKey | None = None,
        affinity_header: str | None = None,
        **params: Any,
    ) -> None:
        if cache_key not in (None, "session", "role"):
            raise ValueError("cache_key must be 'session', 'role' or None.")
        self.model = model
        self.name = name if name is not None else self.provider
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.cache_key: CacheKey | None = cache_key
        self.affinity_header = affinity_header
        self.params: dict[str, Any] = params

    def _cache_key_value(self) -> str | None:
        """The cache key for the call running now, or ``None``."""
        call = current_call()
        if self.cache_key is None or call is None:
            return None
        if self.cache_key == "role":
            return call.role
        if call.session_id is None:
            return call.role
        return f"{call.role}:{call.session_id}" if call.role else call.session_id

    def _call_headers(self) -> dict[str, str] | None:
        """Extra HTTP headers for the call running now (session affinity)."""
        call = current_call()
        if self.affinity_header is None or call is None or call.session_id is None:
            return None
        value = f"{call.role}:{call.session_id}" if call.role else call.session_id
        return {self.affinity_header: value}

    @abstractmethod
    async def complete(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> Reply:
        """Run one call and return the whole reply."""

    async def stream(
        self,
        prompt: Prompt | str | Sequence[Message],
        tools: Sequence[Tool] = (),
    ) -> AsyncIterator[Chunk]:
        """Yield the reply as it is generated.

        The last chunk carries the complete :class:`Reply`.  The default
        makes one :meth:`complete` call and yields it as a single chunk.
        """
        reply = await self.complete(prompt, tools)
        yield Chunk(text=reply.content, reply=reply)

    async def batch(
        self,
        prompts: Sequence[Prompt | str | Sequence[Message]],
        tools: Sequence[Tool] = (),
    ) -> list[Reply | BaseException]:
        """Run several prompts at once; replies come back in input order.

        A failed prompt yields its exception in that position instead of
        raising.  The default sends the requests concurrently; servers such
        as vLLM and SGLang batch them on their side.
        """
        return list(
            await asyncio.gather(
                *[self.complete(p, tools) for p in prompts],
                return_exceptions=True,
            )
        )

    async def aclose(self) -> None:
        """Release network resources.  Safe to call more than once."""

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(name={self.name!r}, model={self.model!r})"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def connect_llm(
    company: str,
    *,
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> ChatModel:
    """Create and return a :class:`ChatModel` for *company*.

    Parameters
    ----------
    company:
        One of ``"openai"``, ``"anthropic"``, ``"google"``, ``"local"``,
        ``"vllm"``, or ``"sglang"``.
    model:
        The model identifier passed to the provider (e.g. ``"gpt-4o"``).
    api_key:
        Required for cloud companies (``openai``, ``anthropic``, ``google``).
        Optional for ``local``, ``vllm`` and ``sglang``.
    base_url:
        Required for ``"local"``. Optional for ``"vllm"`` (default
        ``http://localhost:8000/v1``) and ``"sglang"`` (default
        ``http://localhost:30000/v1``), and to point a cloud company at a
        proxy.
    **kwargs:
        ``api="responses"`` (OpenAI only) uses the Responses API instead of
        Chat Completions: needed for reasoning models that call tools.
        Other keys are generation settings (``temperature``, ``max_tokens``, ``top_p``,
        ``stop``) and connection settings (``timeout``, ``max_retries``).
        Anything else is sent to the provider as-is.

    Raises
    ------
    ValueError
        If *company* is unknown, or a required argument is missing.
    """
    from hoppers.providers.anthropic import AnthropicChat
    from hoppers.providers.google import GoogleChat
    from hoppers.providers.openai import OpenAIChat

    match company:
        case "openai" | "anthropic" | "google":
            if api_key is None:
                raise ValueError(
                    f"connect_llm: 'api_key' is required for company {company!r}."
                )
            cls = {"openai": OpenAIChat, "anthropic": AnthropicChat, "google": GoogleChat}[
                company
            ]
            if base_url is not None:
                kwargs["base_url"] = base_url
            api = kwargs.pop("api", "chat")
            if api == "responses":
                if company != "openai":
                    raise ValueError("connect_llm: api='responses' is only for company 'openai'.")
                from hoppers.providers.openai_responses import OpenAIResponses

                return OpenAIResponses(model, api_key=api_key, **kwargs)
            if api != "chat":
                raise ValueError(f"connect_llm: unknown api {api!r}; use 'chat' or 'responses'.")
            return cls(model, api_key=api_key, **kwargs)

        case "local":
            if base_url is None:
                raise ValueError(
                    "connect_llm: 'base_url' is required for company 'local'."
                )
            kwargs.setdefault("name", "local")
            return OpenAIChat(model, api_key=api_key, base_url=base_url, **kwargs)

        case "vllm" | "sglang":
            # The engine stays in its own process. Prefix caching is a server
            # flag (vLLM --enable-prefix-caching, SGLang radix cache); Hoppers
            # still owns the stable prompt prefix that makes that cache hit.
            default = _VLLM_BASE_URL if company == "vllm" else _SGLANG_BASE_URL
            kwargs.setdefault("name", company)
            return OpenAIChat(
                model, api_key=api_key, base_url=base_url or default, **kwargs
            )

        case _:
            known = ", ".join(f"'{n}'" for n in _KNOWN)
            raise ValueError(
                f"connect_llm: unknown company {company!r}. "
                f"Known companies: {known}."
            )


def connect_embedder(
    company: str,
    *,
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> Embedder:
    """Create an embedder for :class:`~hoppers.memory.InMemoryStore`.

    Supports ``"openai"`` and the OpenAI-compatible servers ``"local"``,
    ``"vllm"`` and ``"sglang"`` (Ollama works as ``"local"``).
    """
    from hoppers.providers.openai import OpenAIEmbedder

    match company:
        case "openai":
            if api_key is None:
                raise ValueError(
                    "connect_embedder: 'api_key' is required for company 'openai'."
                )
            if base_url is not None:
                kwargs["base_url"] = base_url
            return OpenAIEmbedder(model, api_key=api_key, **kwargs)
        case "local":
            if base_url is None:
                raise ValueError(
                    "connect_embedder: 'base_url' is required for company 'local'."
                )
            return OpenAIEmbedder(model, api_key=api_key, base_url=base_url, **kwargs)
        case "vllm" | "sglang":
            default = _VLLM_BASE_URL if company == "vllm" else _SGLANG_BASE_URL
            return OpenAIEmbedder(
                model, api_key=api_key, base_url=base_url or default, **kwargs
            )
        case _:
            raise ValueError(
                f"connect_embedder: unknown company {company!r}. "
                "Known companies: 'openai', 'local', 'vllm', 'sglang'."
            )
