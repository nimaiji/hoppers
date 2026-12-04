"""Shared HTTP plumbing for provider adapters: JSON posts, retries, and SSE."""

from __future__ import annotations

import asyncio
import json
import random
import time
from email.utils import parsedate_to_datetime
from typing import Any, AsyncIterator

import httpx

# Status codes worth retrying: timeouts, conflicts, rate limits, overload.
_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# Status codes that mean "the whole connection is going too fast".
_SLOW_DOWN_STATUS = frozenset({429, 529})
# Longest wait honoured from a Retry-After header, in seconds.
_MAX_RETRY_AFTER = 60.0


def _retry_after(headers: httpx.Headers) -> float | None:
    """Seconds from a ``retry-after-ms`` or ``Retry-After`` header, if present."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms:
        try:
            return min(_MAX_RETRY_AFTER, max(0.0, float(raw_ms) / 1000))
        except ValueError:
            pass
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return min(_MAX_RETRY_AFTER, max(0.0, float(raw)))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    return min(_MAX_RETRY_AFTER, max(0.0, when.timestamp() - time.time()))


class ProviderError(Exception):
    """A provider answered with an error status, or sent an error event.

    Attributes
    ----------
    status:
        The HTTP status code, or ``None`` for an error sent inside a stream.
    body:
        The provider's error text.
    """

    def __init__(self, provider: str, status: int | None, body: str) -> None:
        self.provider = provider
        self.status = status
        self.body = body
        where = f"HTTP {status}" if status is not None else "stream error"
        super().__init__(f"{provider} {where}: {body[:500]}")


class TokenBucket:
    """A refilling budget of *rate* units per minute.

    ``take(n)`` waits until *n* units are available, then spends them.
    A request bigger than the whole bucket waits for a full bucket and
    then goes, so it is never stuck forever.
    """

    def __init__(self, per_minute: float) -> None:
        if per_minute <= 0:
            raise ValueError("rate per minute must be > 0.")
        self.capacity = float(per_minute)
        self.rate = float(per_minute) / 60.0  # units per second
        self._level = self.capacity
        self._stamp = time.monotonic()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _refill(self) -> None:
        now = time.monotonic()
        self._level = min(self.capacity, self._level + (now - self._stamp) * self.rate)
        self._stamp = now

    async def take(self, n: float = 1.0) -> None:
        n = min(float(n), self.capacity)
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        # One waiter at a time keeps the order fair (first come, first served).
        async with self._lock:
            while True:
                self._refill()
                if self._level >= n:
                    self._level -= n
                    return
                await asyncio.sleep((n - self._level) / self.rate)


def estimate_tokens(data: bytes) -> int:
    """Rough prompt size for rate limiting: about four bytes of JSON per token."""
    return max(1, len(data) // 4)


class HTTPTransport:
    """One lazily created ``httpx.AsyncClient`` with retries.

    The client is bound to the event loop that first uses it; if a later
    call runs on a different loop (for example a second ``asyncio.run``),
    a fresh client is created for that loop.

    ``max_concurrency`` caps requests in flight on this connection; the
    rest wait their turn.  When the provider says to slow down (429 or
    529), every request on the connection pauses for the ``Retry-After``
    time (or the backoff), not just the one that was refused, so retries
    do not arrive in waves.

    Failures to connect (refused or timed-out connects, a full pool) are
    retried up to ``connect_retries`` times with a short jittered backoff,
    on top of ``max_retries``; the request was never sent, so this is
    always safe.

    ``requests_per_minute`` and ``tokens_per_minute`` add token buckets
    in front of that, for providers that limit by rate rather than by
    concurrency.  Token use is estimated from the request size.

    Connections are spread over several small httpx pools
    (``connections_per_pool`` each, default 4).  httpx's pool scans every
    connection for every request it starts or finishes, so one large pool
    costs CPU that grows with the square of the requests in flight; small
    pools keep that cost flat.  Pass ``connections_per_pool=None`` for a
    single pool.
    """

    def __init__(
        self,
        provider: str,
        base_url: str,
        headers: dict[str, str],
        *,
        timeout: float | None = 120.0,
        max_retries: int = 2,
        max_concurrency: int | None = 64,
        requests_per_minute: float | None = None,
        tokens_per_minute: float | None = None,
        connections_per_pool: int | None = 4,
        connect_retries: int = 6,
    ) -> None:
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1 or None.")
        if connections_per_pool is not None and connections_per_pool < 1:
            raise ValueError("connections_per_pool must be >= 1 or None.")
        self.requests = TokenBucket(requests_per_minute) if requests_per_minute else None
        self.tokens = TokenBucket(tokens_per_minute) if tokens_per_minute else None
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.headers = headers
        self.timeout = timeout
        self.max_retries = max_retries
        self.connect_retries = connect_retries
        self.max_concurrency = max_concurrency
        self.connections_per_pool = connections_per_pool
        # _client is the first pool; _pools holds all of them, in turn.
        self._client: httpx.AsyncClient | None = None
        self._pools: list[httpx.AsyncClient] = []
        self._next_pool = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._slots: asyncio.Semaphore | None = None
        self._slots_loop: asyncio.AbstractEventLoop | None = None
        # Monotonic time before which no new request is sent.
        self._pause_until = 0.0

    # ------------------------------------------------------------------

    def _pool_count(self) -> int:
        per = self.connections_per_pool
        if per is None:
            return 1
        expected = self.max_concurrency or 64
        return max(1, -(-expected // per))

    def _new_client(self, keepalive: int) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self.headers,
            timeout=httpx.Timeout(self.timeout, connect=min(10.0, self.timeout or 10.0)),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=keepalive),
        )

    def client(self) -> httpx.AsyncClient:
        """The pool for the next request (round robin over the pools)."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._loop is not loop:
            n = self._pool_count()
            keepalive = self.connections_per_pool or max(64, self.max_concurrency or 0)
            self._client = self._new_client(keepalive)
            self._pools = [self._client] + [
                self._new_client(keepalive) for _ in range(n - 1)
            ]
            self._loop = loop
        elif not self._pools or self._pools[0] is not self._client:
            # A client set from outside (tests, custom transports) is used alone.
            self._pools = [self._client]
        if len(self._pools) == 1:
            return self._client
        self._next_pool = (self._next_pool + 1) % len(self._pools)
        return self._pools[self._next_pool]

    async def aclose(self) -> None:
        pools = self._pools or ([self._client] if self._client else [])
        if self._client is not None and self._client not in pools:
            pools.append(self._client)
        self._client, self._pools = None, []
        for client in pools:
            if client.is_closed:
                continue
            try:
                await client.aclose()
            except RuntimeError:
                # The client's loop is gone; nothing left to release.
                pass

    def _limiter(self) -> asyncio.Semaphore | None:
        if self.max_concurrency is None:
            return None
        loop = asyncio.get_running_loop()
        if self._slots is None or self._slots_loop is not loop:
            self._slots = asyncio.Semaphore(self.max_concurrency)
            self._slots_loop = loop
        return self._slots

    async def _wait_if_paused(self) -> None:
        delay = self._pause_until - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

    async def _admit(self, data: bytes) -> None:
        """Wait for the pause, the request bucket and the token bucket."""
        await self._wait_if_paused()
        if self.requests is not None:
            await self.requests.take(1)
        if self.tokens is not None:
            await self.tokens.take(estimate_tokens(data))

    @staticmethod
    def _encode(body: dict[str, Any]) -> bytes:
        return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()

    def _request_headers(self, extra: dict[str, str] | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if extra:
            headers.update(extra)
        return headers

    def _note_refusal(self, attempt: int, resp: httpx.Response) -> None:
        """Honour ``Retry-After``; on 429/529 pause the whole connection.

        The pause is applied at the top of every request loop, so this
        request and every other one on the connection wait it out.
        """
        hinted = _retry_after(resp.headers)
        if hinted is None and resp.status_code not in _SLOW_DOWN_STATUS:
            return
        delay = hinted if hinted is not None else min(8.0, 0.5 * 2**attempt)
        until = time.monotonic() + delay
        if resp.status_code in _SLOW_DOWN_STATUS or hinted is not None:
            self._pause_until = max(self._pause_until, until)

    async def _backoff(self, attempt: int) -> None:
        await asyncio.sleep(min(8.0, 0.5 * 2**attempt) * (0.75 + random.random() / 2))

    async def _connect_backoff(self, attempt: int) -> None:
        # Short and fully jittered, so a burst of refused connects spreads out.
        await asyncio.sleep(min(2.0, 0.05 * 2**attempt) * random.random())

    # ------------------------------------------------------------------

    async def post_json(
        self,
        path: str,
        body: dict[str, Any],
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """POST *body* as JSON and return the parsed JSON reply."""
        attempt = 0
        connects = 0
        slots = self._limiter()
        # Serialize once; retries and the rate limiter reuse the bytes.
        data = self._encode(body)
        hdrs = self._request_headers(headers)
        while True:
            await self._admit(data)
            try:
                if slots is None:
                    resp = await self.client().post(
                        path, content=data, params=params, headers=hdrs
                    )
                else:
                    async with slots:
                        resp = await self.client().post(
                            path, content=data, params=params, headers=hdrs
                        )
            except _NOT_SENT:
                # The request never left, so trying again is always safe.
                if connects >= self.connect_retries:
                    raise
                await self._connect_backoff(connects)
                connects += 1
                continue
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt >= self.max_retries:
                    raise
                await self._backoff(attempt)
                attempt += 1
                continue
            if resp.status_code < 400:
                return resp.json()
            if resp.status_code in _RETRY_STATUS and attempt < self.max_retries:
                # The slot is already released, so others can go meanwhile.
                self._note_refusal(attempt, resp)
                await self._backoff(attempt)
                attempt += 1
                continue
            raise ProviderError(self.provider, resp.status_code, resp.text)

    async def stream_sse(
        self,
        path: str,
        body: dict[str, Any],
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """POST *body* and yield ``(event, data)`` pairs from the SSE reply.

        Retries happen only before the first event arrives, so no event is
        ever delivered twice.
        """
        attempt = 0
        connects = 0
        started = False
        slots = self._limiter()
        data = self._encode(body)
        hdrs = self._request_headers(headers)
        while True:
            await self._admit(data)
            refused: httpx.Response | None = None
            not_sent = False
            if slots is not None:
                await slots.acquire()
            try:
                async with self.client().stream(
                    "POST", path, content=data, params=params, headers=hdrs
                ) as resp:
                    if resp.status_code >= 400:
                        text = (await resp.aread()).decode("utf-8", "replace")
                        if resp.status_code in _RETRY_STATUS and attempt < self.max_retries:
                            refused = resp
                            raise _Retry()
                        raise ProviderError(self.provider, resp.status_code, text)
                    async for item in _parse_sse(resp.aiter_lines()):
                        started = True
                        yield item
                    return
            except _Retry:
                pass
            except _NOT_SENT:
                # Nothing was sent or yielded, so trying again is safe.
                if connects >= self.connect_retries:
                    raise
                not_sent = True
            except (httpx.TimeoutException, httpx.TransportError):
                if started or attempt >= self.max_retries:
                    raise
            finally:
                if slots is not None:
                    slots.release()
            if not_sent:
                await self._connect_backoff(connects)
                connects += 1
                continue
            if refused is not None:
                self._note_refusal(attempt, refused)
            await self._backoff(attempt)
            attempt += 1


# Failures where the request never reached the server.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class _Retry(Exception):
    pass


async def _parse_sse(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str, str]]:
    event = ""
    data: list[str] = []
    async for line in lines:
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        key, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if key == "event":
            event = value
        elif key == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def loads_args(raw: str | None) -> dict[str, Any]:
    """Parse a tool call's JSON arguments.

    Invalid JSON is kept under ``_invalid_arguments`` so the tool call fails
    with a readable result instead of crashing the turn.
    """
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"_invalid_arguments": raw}
    return value if isinstance(value, dict) else {"_invalid_arguments": raw}
