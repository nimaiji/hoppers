"""Web scraper: fetch a page and return clean text, links or a CSS selection."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Sequence
from urllib.parse import urljoin

import httpx

from hoppers.toolchain._common import decode, guarded_request, make_client, need, truncate
from hoppers.tools import Tool

_SKIP = {"script", "style", "noscript", "template", "svg", "head", "iframe"}
_BLOCK = {
    "p", "div", "section", "article", "main", "li", "ul", "ol", "tr", "table", "br", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "header", "footer", "nav", "form",
}


class _Extractor(HTMLParser):
    """Collects visible text, the title and links."""

    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base
        self.title = ""
        self.parts: list[str] = []
        self.links: list[tuple[str, str]] = []
        self._skip = 0
        self._in_title = False
        self._href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "title":
            self._in_title = True
        if tag in _SKIP and tag != "head":
            self._skip += 1
        if tag in _BLOCK:
            self.parts.append("\n")
            if tag.startswith("h") and len(tag) == 2:
                self.parts.append("#" * int(tag[1]) + " ")
            elif tag == "li":
                self.parts.append("- ")
        if tag == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self._href, self._link_text = urljoin(self.base, href), []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in _SKIP and tag != "head" and self._skip:
            self._skip -= 1
        if tag in _BLOCK:
            self.parts.append("\n")
        if tag == "a" and self._href:
            text = " ".join("".join(self._link_text).split())
            self.links.append((text, self._href))
            self._href = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._skip:
            return
        self.parts.append(data)
        if self._href is not None:
            self._link_text.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r" ?\n ?", "\n", raw)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def html_to_text(html: str, base: str = "") -> tuple[str, str, list[tuple[str, str]]]:
    """Return ``(title, text, links)`` for an HTML document."""
    ex = _Extractor(base)
    ex.feed(html)
    ex.close()
    return ex.title.strip(), ex.text(), ex.links


class WebTools:
    """``fetch_url``: read a web page as text.

    Parameters
    ----------
    allowed_hosts:
        Only fetch these hosts (and their subdomains).  ``None`` means any
        public host.
    allow_private:
        Allow loopback and private-network addresses.  Off by default so a
        model cannot be talked into probing your LAN or cloud metadata.
    max_bytes:
        Largest body downloaded.
    client:
        A shared ``httpx.AsyncClient`` (tests pass one with a mock
        transport).  By default a pooled client is created on first use.
    """

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] | None = None,
        allow_private: bool = False,
        max_bytes: int = 2_000_000,
        max_chars: int = 12_000,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.allowed_hosts = allowed_hosts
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

    async def fetch_url(
        self,
        url: str,
        selector: str | None = None,
        include_links: bool = False,
        max_chars: int | None = None,
    ) -> str:
        """Fetch a web page and return its readable text (headings as '#', list items as '-').

        Pass a CSS selector (e.g. 'article' or 'table.stats') to keep only part of the page.
        Set include_links to list the page's links after the text. JSON and plain text are returned as is.
        """
        resp, body, clipped = await guarded_request(
            self.client,
            "GET",
            url,
            allowed_hosts=self.allowed_hosts,
            allow_private=self.allow_private,
            max_bytes=self.max_bytes,
        )
        limit = max_chars or self.max_chars
        head = f"{resp.status_code} {resp.url}"
        if resp.status_code >= 400:
            return f"{head}\n{truncate(decode(body, resp), 500)}"
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        text = decode(body, resp)
        if "html" not in ctype and ctype and not ctype.endswith(("xml", "xhtml")):
            if ctype.endswith("json"):
                try:
                    text = json.dumps(json.loads(text), indent=1, ensure_ascii=False)
                except ValueError:
                    pass
            elif not ctype.startswith("text/"):
                return f"{head}\n[{ctype} content, {len(body)} bytes, not text]"
            tail = "\n[download was cut at the byte limit]" if clipped else ""
            return f"{head}\n{truncate(text, limit, note='page')}{tail}"

        base = str(resp.url)
        if selector:
            parser = need("selectolax.lexbor", "web")
            tree = parser.LexborHTMLParser(text)
            nodes = tree.css(selector)
            if not nodes:
                return f"{head}\nno elements match {selector!r}"
            text = "\n".join(n.html for n in nodes)
        title, content, links = html_to_text(text, base)
        out = [head]
        if title and not selector:
            out.append(f"Title: {title}")
        out.append(truncate(content, limit, note="page"))
        if clipped:
            out.append("[download was cut at the byte limit]")
        if include_links and links:
            seen: set[str] = set()
            lines = []
            for label, href in links:
                if href not in seen:
                    seen.add(href)
                    lines.append(f"- {label or '(no text)'}: {href}")
            out.append("Links:\n" + "\n".join(lines[:100]))
        return "\n\n".join(out)

    def tools(self) -> list[Tool]:
        return [Tool(self.fetch_url, name="fetch_url")]
