"""Minimal asyncio HTTP server that serves the live dashboard.

:func:`serve` is an async context manager that:

1. Creates a :class:`~hoppers.visualization.trace.Trace` and attaches it
   to ``app._trace``.
2. Binds a TCP server on ``127.0.0.1`` (loopback only).
3. Serves three endpoints:

   * ``GET /``  – the single-page dashboard (HTML + embedded CSS/JS).
   * ``GET /snapshot``  – the current :meth:`~hoppers.core.app.App.snapshot`
     as JSON (useful for tests and curl).
   * ``GET /events``  – a Server-Sent Events stream that pushes a new
     snapshot roughly ten times per second.

No third-party Python dependency is added; the server is built on
:mod:`asyncio` streams.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, AsyncIterator

if TYPE_CHECKING:
    from hoppers.core.app import App

_STATIC = pathlib.Path(__file__).parent / "static"

# ---------------------------------------------------------------------------
# Request handler helpers
# ---------------------------------------------------------------------------

_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
}


def _ok_headers(content_type: str, length: int, extra: str = "") -> bytes:
    return (
        f"HTTP/1.1 200 OK\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {length}\r\n"
        f"Cache-Control: no-cache\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"{extra}"
        f"\r\n"
    ).encode()


async def _send_bytes(
    writer: asyncio.StreamWriter,
    content_type: str,
    body: bytes,
) -> None:
    writer.write(_ok_headers(content_type, len(body)))
    writer.write(body)
    await writer.drain()


async def _send_404(writer: asyncio.StreamWriter) -> None:
    body = b"Not Found"
    writer.write(
        f"HTTP/1.1 404 Not Found\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        + body
    )
    await writer.drain()


async def _stream_sse(
    reader: asyncio.StreamReader,  # noqa: ARG001  kept for symmetry
    writer: asyncio.StreamWriter,
    app: "App",
) -> None:
    writer.write(
        (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: keep-alive\r\n"
            "X-Accel-Buffering: no\r\n"
            "\r\n"
        ).encode()
    )
    await writer.drain()
    while True:
        # Build the snapshot; guard against any serialization error so the
        # SSE stream does not silently die on bad data.
        try:
            snap = app.snapshot()
            data = json.dumps(snap, separators=(",", ":"))
        except Exception:  # noqa: BLE001
            await asyncio.sleep(0.1)
            continue

        try:
            writer.write(f"data: {data}\n\n".encode())
            await writer.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        except Exception:  # noqa: BLE001
            return

        await asyncio.sleep(0.1)  # ~10 Hz


# ---------------------------------------------------------------------------
# Per-connection handler
# ---------------------------------------------------------------------------


async def _handle(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    app: "App",
) -> None:
    try:
        raw = await asyncio.wait_for(reader.readline(), timeout=10.0)
        if not raw:
            return
        parts = raw.decode(errors="replace").split()
        if len(parts) < 2:
            return
        path = parts[1].split("?")[0]

        # Drain the rest of the HTTP request headers.
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if line in (b"\r\n", b"\n", b""):
                break

        if path in ("/", "/index.html"):
            body = (_STATIC / "index.html").read_bytes()
            await _send_bytes(writer, "text/html; charset=utf-8", body)

        elif path == "/snapshot":
            body = json.dumps(app.snapshot(), separators=(",", ":")).encode()
            await _send_bytes(writer, "application/json", body)

        elif path == "/events":
            # SSE keeps the connection alive; control stays in _stream_sse.
            await _stream_sse(reader, writer, app)

        else:
            await _send_404(writer)

    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass
    except Exception:  # noqa: BLE001
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()
            await writer.wait_closed()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@asynccontextmanager
async def serve(
    app: "App",
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    keep_alive: bool = False,
) -> AsyncIterator[str]:
    """Attach a live dashboard to *app* and serve it on *host*:*port*.

    Returns the URL as the context-manager value.

    Parameters
    ----------
    port:
        TCP port for the dashboard server (default ``8765``).
    host:
        Bind address (default ``"127.0.0.1"``).
    keep_alive:
        When ``True``, keep the server running after the ``async with``
        block exits (e.g. after the game finishes) so the last state can
        still be inspected in the browser.  The server stays up until
        ``asyncio.CancelledError`` propagates (Ctrl+C).  Defaults to
        ``False``.

    Usage::

        async with hop.App(...) as app:
            async with serve(app, port=8765, keep_alive=True) as url:
                print(f"Dashboard → {url}")
                # run your sessions here
        # With keep_alive=True, the server stays up until Ctrl+C here.

    The server binds to ``127.0.0.1`` only and has no authentication,
    so it is safe for local development but should not be exposed to a
    network interface.
    """
    from hoppers.visualization.trace import Trace

    trace = Trace()
    app._trace = trace

    _conn_tasks: list[asyncio.Task[None]] = []

    async def _handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            _conn_tasks.append(task)
        try:
            await _handle(reader, writer, app)
        finally:
            if task is not None and task in _conn_tasks:
                _conn_tasks.remove(task)

    server = await asyncio.start_server(_handler, host=host, port=port)
    actual_port = server.sockets[0].getsockname()[1]
    url = f"http://{host}:{actual_port}"
    print(f"\n  Hoppers visualization  →  {url}\n")

    try:
        async with server:
            yield url
            # keep_alive: hold the server open after the caller's block exits.
            if keep_alive:
                print(
                    f"  Game finished — dashboard still live at {url}\n"
                    "  Press Ctrl+C to stop.\n"
                )
                try:
                    while True:
                        await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    pass
    finally:
        # Cancel open SSE connections so they don't block shutdown.
        for task in list(_conn_tasks):
            task.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*_conn_tasks, return_exceptions=True)
        app._trace = None
