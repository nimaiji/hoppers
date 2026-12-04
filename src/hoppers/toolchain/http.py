"""General HTTP/API request tool and web search."""

from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from hoppers.toolchain._common import decode, guarded_request, make_client, truncate
from hoppers.tools import Tool


class HttpTools:
    """``http_request``: call an API.

    Parameters
    ----------
    allowed_hosts:
        Hosts (and subdomains) the model may call.  Strongly recommended;
        ``None`` allows any public host.
    headers:
        Headers added to every request, such as an ``Authorization`` token.
        The model never sees them.
    allow_private, max_bytes, max_chars, client:
        As for :class:`~hoppers.toolchain.web.WebTools`.
    """

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_private: bool = False,
        max_bytes: int = 2_000_000,
        max_chars: int = 12_000,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.allowed_hosts = allowed_hosts
        self.headers = dict(headers or {})
        self.allow_private = allow_private
        self.max_bytes = max_bytes
        self.max_chars = max_chars
        self._client = client

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = make_client()
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def http_request(
        self,
        url: str,
        method: str = "GET",
        params: dict | None = None,
        json_body: Any = None,
        body: str | None = None,
        headers: dict | None = None,
    ) -> str:
        """Send an HTTP request and return the status and body. JSON bodies are pretty-printed."""
        method = method.upper()
        if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"):
            raise ValueError(f"unsupported method {method!r}")
        kw: dict[str, Any] = {"headers": {**(headers or {}), **self.headers}}
        if params:
            kw["params"] = params
        if json_body is not None:
            kw["json"] = json_body
        elif body is not None:
            kw["content"] = body.encode()
        resp, raw, clipped = await guarded_request(
            self.client,
            method,
            url,
            allowed_hosts=self.allowed_hosts,
            allow_private=self.allow_private,
            max_bytes=self.max_bytes,
            **kw,
        )
        text = decode(raw, resp)
        if "json" in resp.headers.get("content-type", ""):
            try:
                text = json.dumps(json.loads(text), indent=1, ensure_ascii=False)
            except ValueError:
                pass
        suffix = "\n[download was cut at the byte limit]" if clipped else ""
        return f"{resp.status_code} {resp.reason_phrase}\n{truncate(text, self.max_chars, note='body')}{suffix}"

    def tools(self) -> list[Tool]:
        return [Tool(self.http_request, name="http_request")]


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------


class _DDGParser(HTMLParser):
    """Pulls results out of DuckDuckGo's HTML endpoint."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._mode: str | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if tag == "a" and "result__a" in cls:
            href = a.get("href", "")
            q = parse_qs(urlparse(href).query).get("uddg")
            self.results.append({"title": "", "url": unquote(q[0]) if q else href, "snippet": ""})
            self._mode = "title"
        elif "result__snippet" in cls and self.results:
            self._mode = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "td", "div"):
            self._mode = None

    def handle_data(self, data: str) -> None:
        if self._mode and self.results:
            self.results[-1][self._mode] += data


def parse_duckduckgo(html: str) -> list[dict[str, str]]:
    p = _DDGParser()
    p.feed(html)
    return [
        {k: " ".join(v.split()) for k, v in r.items()} for r in p.results if r["url"].startswith("http")
    ]


def parse_brave(data: dict) -> list[dict[str, str]]:
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")}
        for r in data.get("web", {}).get("results", [])
    ]


def parse_tavily(data: dict) -> list[dict[str, str]]:
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
        for r in data.get("results", [])
    ]


class SearchTools:
    """``web_search`` over a pluggable backend.

    Parameters
    ----------
    backend:
        ``"duckduckgo"`` (no key, scrapes the HTML endpoint, so it can
        break or rate-limit), ``"brave"`` (``BRAVE_API_KEY``) or
        ``"tavily"`` (``TAVILY_API_KEY``).  The keys are read from the
        environment unless ``api_key`` is given.
    """

    def __init__(
        self,
        backend: str = "duckduckgo",
        *,
        api_key: str | None = None,
        max_results: int = 5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if backend not in ("duckduckgo", "brave", "tavily"):
            raise ValueError(f"unknown search backend {backend!r}")
        self.backend = backend
        self.max_results = max_results
        env = {"brave": "BRAVE_API_KEY", "tavily": "TAVILY_API_KEY"}.get(backend)
        self.api_key = api_key or (os.environ.get(env) if env else None)
        if env and not self.api_key:
            raise ValueError(f"the {backend} backend needs an API key: set {env} or pass api_key")
        self._client = client

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = make_client()
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def web_search(self, query: str, max_results: int | None = None) -> str:
        """Search the web. Returns numbered results with title, URL and a snippet."""
        n = min(max_results or self.max_results, 20)
        if self.backend == "duckduckgo":
            r = await self.client.post("https://html.duckduckgo.com/html/", data={"q": query})
            r.raise_for_status()
            results = parse_duckduckgo(r.text)
        elif self.backend == "brave":
            r = await self.client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": n},
                headers={"X-Subscription-Token": self.api_key or "", "Accept": "application/json"},
            )
            r.raise_for_status()
            results = parse_brave(r.json())
        else:
            r = await self.client.post(
                "https://api.tavily.com/search",
                json={"query": query, "max_results": n},
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            r.raise_for_status()
            results = parse_tavily(r.json())
        return format_results(results[:n])

    def tools(self) -> list[Tool]:
        return [Tool(self.web_search, name="web_search")]


def format_results(results: list[dict[str, str]]) -> str:
    if not results:
        return "no results"
    return "\n\n".join(
        f"{i}. {r['title']}\n   {r['url']}\n   {truncate(r['snippet'], 300)}".rstrip()
        for i, r in enumerate(results, 1)
    )
