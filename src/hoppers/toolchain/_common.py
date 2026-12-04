"""Shared helpers for the toolchain: sandboxed paths, truncation, network guard."""

from __future__ import annotations

import asyncio
import importlib
import ipaddress
import socket
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urljoin, urlparse

import httpx


class MissingExtra(ImportError):
    """An optional dependency is not installed."""

    def __init__(self, module: str, extra: str) -> None:
        super().__init__(f"{module!r} is required: pip install 'hoppers[{extra}]'")


def need(module: str, extra: str) -> Any:
    """Import an optional dependency or raise :class:`MissingExtra`."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingExtra(module, extra) from exc


def truncate(text: str, limit: int, *, note: str = "output") -> str:
    """Cut *text* to *limit* characters, saying how much was dropped."""
    if limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}\n[... {note} truncated: {len(text) - limit} more characters]"


# ---------------------------------------------------------------------------
# Sandboxed filesystem paths
# ---------------------------------------------------------------------------


class Sandbox:
    """A working-directory root that paths may not escape.

    Relative paths resolve against the root.  Absolute paths are accepted
    only if they land inside it.  Symlinks are resolved first, so a link
    pointing outside the root is refused.
    """

    def __init__(self, root: str | Path = ".", *, read_only: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        self.read_only = read_only
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str | Path, *, write: bool = False) -> Path:
        if write and self.read_only:
            raise PermissionError("the file tools are read-only")
        p = Path(path).expanduser()
        full = (p if p.is_absolute() else self.root / p).resolve()
        if full != self.root and not full.is_relative_to(self.root):
            raise PermissionError(f"path {str(path)!r} is outside the working directory")
        return full

    def rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root)) or "."
        except ValueError:
            return str(path)


# ---------------------------------------------------------------------------
# Guarded HTTP (shared by web and http tools)
# ---------------------------------------------------------------------------


class BlockedURL(PermissionError):
    """The URL is not allowed by the host policy."""


def _is_private(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def check_url(
    url: str, *, allowed_hosts: Sequence[str] | None = None, allow_private: bool = False
) -> None:
    """Raise :class:`BlockedURL` unless *url* may be fetched."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise BlockedURL(f"only http and https URLs are allowed, got {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise BlockedURL("URL has no host")
    if allowed_hosts is not None:
        ok = any(host == h or host.endswith("." + h) for h in allowed_hosts)
        if not ok:
            raise BlockedURL(f"host {host!r} is not in the allowed hosts")
    if allow_private:
        return
    try:
        ips = [host] if _looks_like_ip(host) else await _resolve(host, parsed.port)
    except OSError as exc:
        raise BlockedURL(f"cannot resolve host {host!r}: {exc}") from exc
    for ip in ips:
        if _is_private(ip):
            raise BlockedURL(f"host {host!r} resolves to a private address")


def _looks_like_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


async def _resolve(host: str, port: int | None) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    return [str(i[4][0]) for i in infos]


async def guarded_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    allowed_hosts: Sequence[str] | None = None,
    allow_private: bool = False,
    max_bytes: int = 2_000_000,
    max_redirects: int = 5,
    **kwargs: Any,
) -> tuple[httpx.Response, bytes, bool]:
    """Send a request, checking every redirect hop and capping the body.

    Returns ``(response, body, clipped)``.  The host check runs before each
    hop, so a public page cannot redirect the tool into a private network.
    (A DNS rebinding race between check and connect is not covered.)
    """
    for _ in range(max_redirects + 1):
        await check_url(url, allowed_hosts=allowed_hosts, allow_private=allow_private)
        async with client.stream(method, url, follow_redirects=False, **kwargs) as resp:
            if resp.is_redirect and "location" in resp.headers:
                url = urljoin(str(resp.url), resp.headers["location"])
                if resp.status_code in (301, 302, 303):
                    method, kwargs = "GET", {k: v for k, v in kwargs.items() if k in ("headers", "params")}
                continue
            chunks: list[bytes] = []
            size = 0
            clipped = False
            async for chunk in resp.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    chunks.append(chunk[: max_bytes - (size - len(chunk))])
                    clipped = True
                    break
                chunks.append(chunk)
            return resp, b"".join(chunks), clipped
    raise BlockedURL(f"too many redirects (more than {max_redirects})")


def make_client(timeout: float = 20.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=timeout,
        headers={"User-Agent": "hoppers-toolchain/0.1"},
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )


def decode(body: bytes, resp: httpx.Response) -> str:
    return body.decode(resp.encoding or "utf-8", errors="replace")
