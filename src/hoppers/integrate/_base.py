"""Shared pieces: secrets, HTTP client, connector and channel base classes."""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping, Sequence

import httpx

from hoppers.tools import Tool


class IntegrationError(RuntimeError):
    """A service refused or failed a request.  Messages never contain credentials."""


class MissingCredential(IntegrationError):
    """A required token or password was neither passed nor found in the environment."""


class Secret:
    """A credential that does not print.  ``repr`` and ``str`` hide the value."""

    __slots__ = ("_value",)

    def __init__(self, value: str | None = None, *, env: str | None = None, what: str = "credential"):
        v = value or (os.environ.get(env) if env else None)
        if not v:
            hint = f" (pass it or set ${env})" if env else ""
            raise MissingCredential(f"missing {what}{hint}")
        self._value = v

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(****)"

    __str__ = __repr__


def scrub(text: str, secrets: Sequence[Secret | str]) -> str:
    for s in secrets:
        v = s.reveal() if isinstance(s, Secret) else s
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    return text


def chunks(text: str, size: int) -> list[str]:
    """Split text for services with a message length limit, preferring line breaks."""
    text = text.strip() or "(empty)"
    out: list[str] = []
    while len(text) > size:
        cut = text.rfind("\n", 0, size)
        cut = cut if cut > size // 2 else size
        out.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    out.append(text)
    return out


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n[... {len(text) - limit} more characters]"


def hmac_hex(key: str, data: bytes, algo: Callable[..., Any] = hashlib.sha256) -> str:
    return hmac.new(key.encode(), data, algo).hexdigest()


def safe_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


class Api:
    """A thin httpx wrapper that scrubs secrets out of every error."""

    def __init__(
        self,
        base_url: str,
        *,
        secrets: Sequence[Secret | str] = (),
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.secrets = list(secrets)
        self._kw: dict[str, Any] = dict(headers=dict(headers or {}), auth=auth, timeout=timeout, transport=transport)
        self._client: httpx.AsyncClient | None = None

    def _get(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(**self._kw)
        return self._client

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        data: Any = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        raw: bool = False,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        try:
            r = await self._get().request(
                method, url, params=params, json=json, data=data, content=content, headers=headers
            )
        except httpx.HTTPError as e:
            raise IntegrationError(scrub(f"{type(e).__name__}: {e}", self.secrets)) from None
        if r.status_code >= 400:
            raise IntegrationError(
                scrub(f"{method} {path} failed with {r.status_code}: {r.text[:300]}", self.secrets)
            )
        if raw:
            return r
        if "json" in r.headers.get("content-type", ""):
            return r.json()
        return r.text

    async def get(self, path: str, **kw: Any) -> Any:
        return await self.request("GET", path, **kw)

    async def post(self, path: str, **kw: Any) -> Any:
        return await self.request("POST", path, **kw)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class Connector:
    """Base for tool groups.  Subclasses implement ``read_tools`` and ``write_tools``.

    Reading tools are always offered.  Tools that send, post, upload or
    change something are offered only when the connector was built with
    ``allow_write=True`` (messaging connectors also call it ``allow_send``).
    ``recipients`` limits who a send tool may reach.
    """

    name = "connector"
    _api: Api
    allow_write: bool = False
    recipients: Collection[str] | None = None

    def read_tools(self) -> list[Callable[..., Any]]:
        return []

    def write_tools(self) -> list[Callable[..., Any]]:
        return []

    def tools(self) -> list[Tool]:
        fns = self.read_tools() + (self.write_tools() if self.allow_write else [])
        return [Tool(f, name=f.__name__) for f in fns]

    def _check_recipient(self, to: str) -> None:
        if self.recipients is not None and str(to) not in {str(r) for r in self.recipients}:
            raise PermissionError(f"{to!r} is not in this connector's allowed recipients")

    async def aclose(self) -> None:
        await self._api.aclose()


# ---------------------------------------------------------------------------
# Inbound
# ---------------------------------------------------------------------------


@dataclass
class Inbound:
    """One incoming message, whatever service it came from."""

    channel: str
    chat_id: str
    sender: str
    text: str
    message_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class WebhookReply:
    """What a channel wants answered to a webhook call, plus the messages it carried."""

    status: int = 200
    body: str = ""
    content_type: str = "text/plain"
    messages: list[Inbound] = field(default_factory=list)


class Channel:
    """A two-way chat endpoint a :class:`~hoppers.integrate.Router` can serve.

    Override ``webhook`` (push) and/or ``poll`` (pull), and ``send``.
    ``webhook`` must verify the caller's signature or secret and answer 401
    for anything it cannot verify.
    """

    name = "channel"
    max_chars = 4000
    poll_interval = 2.0

    @property
    def polling(self) -> bool:
        """Whether the router should call ``poll`` (true when the channel implements it)."""
        return type(self).poll is not Channel.poll

    async def webhook(
        self, method: str, query: Mapping[str, str], headers: Mapping[str, str], body: bytes
    ) -> WebhookReply:
        return WebhookReply(404, "this channel has no webhook")

    async def poll(self) -> list[Inbound]:
        return []

    async def send(self, chat_id: str, text: str) -> None:
        raise NotImplementedError

    async def aclose(self) -> None:
        api = getattr(self, "_api", None)
        if api is not None:
            await api.aclose()
