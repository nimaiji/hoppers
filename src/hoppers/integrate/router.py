"""Route incoming chat messages to Hoppers sessions and send the answers back."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from typing import Any, Collection, Mapping, Sequence

from hoppers.integrate._base import Channel, Inbound

log = logging.getLogger("hoppers.integrate")


class Router:
    """Connect channels to an :class:`hoppers.App`.

    Each chat becomes one session (id ``"<channel>:<chat id>"``), so a
    Telegram chat, a Slack thread or an email address keeps its own history.
    Messages in one chat are handled in order; different chats run in
    parallel.

    Parameters
    ----------
    app:
        The Hoppers app.  Use it as an async context manager, or mount the
        router into ``hoppers serve``, which does that for you.
    channels:
        The channels to serve.
    allow:
        Who may talk to the agent: ``{"telegram": ["12345", "alice"]}``.
        Entries match the sender or the chat id.  Use ``"*"`` for anyone on
        that channel.  Required, because an open bot spends your model budget
        for strangers; pass ``open=True`` to skip the check on purpose.
    role, instruction:
        Passed to ``app.session``.
    max_per_minute:
        Messages per chat per minute before further ones are dropped.
    error_reply:
        Text sent to the chat when a turn fails, or ``None`` to stay silent.
    """

    def __init__(
        self,
        app: Any,
        channels: Sequence[Channel],
        *,
        allow: Mapping[str, Collection[str] | str] | None = None,
        open: bool = False,
        role: str | None = None,
        instruction: str = "",
        max_sessions: int = 10_000,
        max_per_minute: int = 20,
        error_reply: str | None = "Sorry, something went wrong. Please try again.",
        label_sender: bool = False,
    ) -> None:
        if allow is None and not open:
            raise ValueError("pass allow={channel: [ids]} (or open=True) so strangers cannot use the agent")
        self.app = app
        self.channels = {c.name: c for c in channels}
        if len(self.channels) != len(channels):
            raise ValueError("two channels share a name")
        self.allow = dict(allow or {})
        self.open = open
        self.role = role
        self.instruction = instruction
        self.max_sessions = max_sessions
        self.max_per_minute = max_per_minute
        self.error_reply = error_reply
        self.label_sender = label_sender
        self._sessions: OrderedDict[str, Any] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._recent: dict[str, deque[float]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._pollers: list[asyncio.Task] = []

    # -- policy ---------------------------------------------------------

    def permitted(self, m: Inbound) -> bool:
        if self.open:
            return True
        rule = self.allow.get(m.channel)
        if rule is None:
            return False
        if rule == "*":
            return True
        ids = {str(x).lstrip("@").lower() for x in ([rule] if isinstance(rule, str) else rule)}
        return str(m.sender).lstrip("@").lower() in ids or str(m.chat_id).lower() in ids

    def _rate_ok(self, sid: str) -> bool:
        now = time.monotonic()
        q = self._recent.setdefault(sid, deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.max_per_minute:
            return False
        q.append(now)
        return True

    def _duplicate(self, m: Inbound) -> bool:
        if not m.message_id:
            return False
        key = f"{m.channel}:{m.message_id}"
        if key in self._seen:
            return True
        self._seen[key] = None
        while len(self._seen) > 5_000:
            self._seen.popitem(last=False)
        return False

    # -- handling -------------------------------------------------------

    def _session(self, sid: str) -> Any:
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        while len(self._sessions) >= self.max_sessions:
            old = next((k for k in self._sessions if not self._locks.get(k, asyncio.Lock()).locked()), None)
            if old is None:
                break
            del self._sessions[old]
            self._locks.pop(old, None)
        role = self.role or next(iter(self.app._agents))
        s = self.app.session(sid, role=role, instruction=self.instruction)
        self._sessions[sid] = s
        return s

    async def handle(self, m: Inbound) -> str | None:
        """Run one turn for *m* and send the answer.  Returns the answer text."""
        channel = self.channels[m.channel]
        if not m.text.strip() or self._duplicate(m):
            return None
        if not self.permitted(m):
            log.warning("integrate: ignored message from %s on %s (not allowed)", m.sender, m.channel)
            return None
        sid = f"{m.channel}:{m.chat_id}"
        if not self._rate_ok(sid):
            log.warning("integrate: rate limit hit for %s", sid)
            return None
        lock = self._locks.setdefault(sid, asyncio.Lock())
        async with lock:
            try:
                text = f"{m.sender}: {m.text}" if self.label_sender else m.text
                result = await self.app.submit(self._session(sid), text)
                answer = (result.response.content or "").strip()
                if answer:
                    await channel.send(m.chat_id, answer)
                return answer
            except Exception:
                log.exception("integrate: turn failed for %s", sid)
                if self.error_reply:
                    try:
                        await channel.send(m.chat_id, self.error_reply)
                    except Exception:
                        log.exception("integrate: could not send the error reply")
                return None

    def _spawn(self, messages: list[Inbound]) -> None:
        for m in messages:
            t = asyncio.create_task(self.handle(m))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for in-flight turns (useful in tests and on shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # -- polling --------------------------------------------------------

    async def _poll_loop(self, channel: Channel) -> None:
        delay = channel.poll_interval
        while True:
            try:
                messages = await channel.poll()
                self._spawn(messages)
                delay = channel.poll_interval
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("integrate: polling %s failed", channel.name)
                delay = min(delay * 2, 60.0)
            await asyncio.sleep(delay)

    def start(self) -> None:
        """Start polling channels (those that implement ``poll``)."""
        for ch in self.channels.values():
            if ch.polling and not any(p.get_name() == ch.name for p in self._pollers):
                self._pollers.append(asyncio.create_task(self._poll_loop(ch), name=ch.name))

    async def stop(self, grace: float = 30.0) -> None:
        for p in self._pollers:
            p.cancel()
        await asyncio.gather(*self._pollers, return_exceptions=True)
        self._pollers.clear()
        try:
            await asyncio.wait_for(self.drain(), grace)
        except asyncio.TimeoutError:
            pass
        for ch in self.channels.values():
            await ch.aclose()

    # -- web ------------------------------------------------------------

    def routes(self) -> list[Any]:
        """Starlette routes: ``/integrate/<channel>`` for every channel's webhook."""
        from starlette.requests import Request
        from starlette.responses import Response
        from starlette.routing import Route

        async def hook(request: Request) -> Response:
            channel = self.channels.get(request.path_params["name"])
            if channel is None:
                return Response("unknown channel", status_code=404)
            body = await request.body()
            reply = await channel.webhook(
                request.method, dict(request.query_params), dict(request.headers), body
            )
            self._spawn(reply.messages)
            return Response(reply.body, status_code=reply.status, media_type=reply.content_type)

        return [Route("/integrate/{name}", hook, methods=["GET", "POST"])]

    def mount(self, service: Any) -> Any:
        """Add the webhook routes to a ``hoppers serve`` application and run
        pollers and shutdown with its lifespan.  Returns *service*."""
        service.router.routes.extend(self.routes())
        inner = service.router.lifespan_context

        @asynccontextmanager
        async def lifespan(a: Any):
            async with inner(a):
                self.start()
                try:
                    yield
                finally:
                    await self.stop()

        service.router.lifespan_context = lifespan
        return service

    def asgi(self) -> Any:
        """A standalone ASGI app: the webhooks, ``/healthz``, and the app's lifecycle."""
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Route

        @asynccontextmanager
        async def lifespan(_: Any):
            await self.app.__aenter__()
            self.start()
            try:
                yield
            finally:
                await self.stop()
                await self.app.aclose()

        async def healthz(_: Any) -> JSONResponse:
            return JSONResponse({"status": "ok", "channels": sorted(self.channels)})

        return Starlette(routes=[*self.routes(), Route("/healthz", healthz)], lifespan=lifespan)

    def serve(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        """Run :meth:`asgi` with uvicorn (needs ``hoppers[serve]``)."""
        import uvicorn

        uvicorn.run(self.asgi(), host=host, port=port)
