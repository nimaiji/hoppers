"""Deterministic OpenAI-compatible mock server (stdlib asyncio only).

Every framework under test talks to this same server, so the only thing that
differs between runs is the framework.  Implements ``POST /v1/chat/completions``
(streaming SSE and non-streaming, tool calls, usage with cached tokens),
``GET /v1/models``, ``GET /stats`` and ``POST /reset``.

Run standalone:  python -m hopeval.server --port 0 [--seed N] [--latency JSON]
It prints ``PORT <n>`` on stdout once listening.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict

from . import policy
from .sim import LatencyModel, PrefixCache, tokens_of


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def _neutral(body_messages: list[dict]) -> list[dict]:
    out = []
    for m in body_messages:
        role = m.get("role", "user")
        if role in ("developer",):
            role = "system"
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
        out.append({"role": role, "content": _text(m.get("content")), "tool_calls": calls})
    return out


class MockServer:
    def __init__(self, seed=0, latency: LatencyModel | None = None, tools_per_turn=1,
                 cache_blocks=None, record=True):
        self.seed = seed
        self.latency = latency
        self.tools_per_turn = tools_per_turn
        self.cache = PrefixCache(cache_blocks)
        self.sem: asyncio.Semaphore | None = None
        self.log: list[dict] = []
        self.record = record
        self.inflight = 0
        self.max_inflight = 0
        self.upstream: str | None = None
        self.upstream_model: str | None = None
        self.client = None

    def reset(self):
        self.log.clear()
        self.cache.clear()
        self.max_inflight = 0

    # -------------------------------------------------------------- completion
    async def _serve(self, body: dict, writer) -> None:
        msgs = _neutral(body.get("messages", []))
        # A tool-less request (e.g. a framework's title/summary call) still works.
        content, calls, key, step = policy.decide(msgs, self.tools_per_turn)
        toks = tokens_of(msgs)
        cached = self.cache.lookup_and_insert(toks)
        out_tokens = len(content.split()) + 4 * len(calls) + 1
        usage = {
            "prompt_tokens": len(toks),
            "completion_tokens": out_tokens,
            "total_tokens": len(toks) + out_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        lm = self.latency
        if lm:
            jit = policy.rng_for(self.seed, key, step).lognormvariate(0.0, lm.jitter_sigma)
            ttft, dec = lm.times(jit, len(toks) - cached, out_tokens)
        else:
            ttft = dec = 0.0

        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        t_arr = time.perf_counter()
        if lm:
            if self.sem is None:
                self.sem = asyncio.Semaphore(lm.slots)
            await self.sem.acquire()
        slot_wait = time.perf_counter() - t_arr
        stream = bool(body.get("stream"))
        cid = f"chatcmpl-{abs(hash((key, step))) % 10**8:08d}"
        model = body.get("model", "mock")
        tc_json = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
            for c in calls
        ]
        finish = "tool_calls" if calls else "stop"
        try:
            if not stream:
                await asyncio.sleep(ttft + dec)
                msg = {"role": "assistant", "content": content or None}
                if tc_json:
                    msg["tool_calls"] = tc_json
                payload = json.dumps({
                    "id": cid, "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage,
                }).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
                )
                await writer.drain()
            else:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
                )

                async def send(obj):
                    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                    writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    await writer.drain()

                def chunk(delta, fin=None, u=None):
                    d = {"id": cid, "object": "chat.completion.chunk", "created": 0,
                         "model": model,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                    if u is not None:
                        d["usage"] = u
                    return d

                await asyncio.sleep(ttft)
                await send(chunk({"role": "assistant", "content": ""}))
                words = content.split()
                n = min(len(words), 4)
                if n:
                    per = max(1, len(words) // n)
                    pieces = [" ".join(words[i:i + per]) for i in range(0, len(words), per)]
                    for i, p in enumerate(pieces):
                        await asyncio.sleep(dec / len(pieces))
                        await send(chunk({"content": p + (" " if i < len(pieces) - 1 else "")}))
                else:
                    await asyncio.sleep(dec)
                for i, c in enumerate(tc_json):
                    await send(chunk({"tool_calls": [{"index": i, **c}]}))
                await send(chunk({}, finish))
                if (body.get("stream_options") or {}).get("include_usage"):
                    d = chunk({}, None, usage)
                    d["choices"] = []
                    await send(d)
                await send(b"[DONE]")
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        finally:
            if lm and self.sem is not None:
                self.sem.release()
            self.inflight -= 1
        if self.record:
            self.log.append({
                "key": key, "step": step, "service_s": ttft + dec, "slot_wait_s": slot_wait,
                "prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached,
                "output_tokens": out_tokens, "t_end": time.perf_counter(),
            })

    # ------------------------------------------------------------- real model
    async def _proxy(self, body: dict, writer) -> None:
        """Forward to a real OpenAI-compatible server (e.g. Ollama), recording
        the same per-call accounting so frameworks stay comparable."""
        import re
        import httpx
        msgs = _neutral(body.get("messages", []))
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        km = re.search(r"tag=(\S+)", last_user) or re.search(r"key=(\S+)", last_user)
        key = km.group(1) if km else "?"
        body = {**body, "model": self.upstream_model or body.get("model")}
        if body.get("stream"):
            body.setdefault("stream_options", {"include_usage": True})
        if self.client is None:
            self.client = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=256))
        t0 = time.perf_counter()
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        usage: dict = {}
        try:
            if not body.get("stream"):
                r = await self.client.post(self.upstream + "/chat/completions", json=body)
                data = r.content
                usage = (r.json().get("usage") or {}) if r.status_code == 200 else {}
                writer.write(f"HTTP/1.1 {r.status_code} X\r\nContent-Type: application/json\r\n"
                             f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
                await writer.drain()
            else:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             b"Transfer-Encoding: chunked\r\n\r\n")
                async with self.client.stream("POST", self.upstream + "/chat/completions", json=body) as r:
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: ") and "usage" in line and line[6:] != "[DONE]":
                            try:
                                usage = json.loads(line[6:]).get("usage") or usage
                            except json.JSONDecodeError:
                                pass
                        data = (line + "\n\n").encode()
                        writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                        await writer.drain()
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        finally:
            self.inflight -= 1
        dt = time.perf_counter() - t0
        det = usage.get("prompt_tokens_details") or {}
        self.log.append({"key": key, "step": 0, "service_s": dt, "slot_wait_s": 0.0,
                         "prompt_tokens": usage.get("prompt_tokens", 0),
                         "cached_tokens": det.get("cached_tokens", 0) or 0,
                         "output_tokens": usage.get("completion_tokens", 0),
                         "t_end": time.perf_counter()})

    # -------------------------------------------------------------------- http
    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                method, path, _ = line.decode().split(" ", 2)
                headers = {}
                while True:
                    h = await reader.readline()
                    if h in (b"\r\n", b"\n", b""):
                        break
                    k, _, v = h.decode().partition(":")
                    headers[k.strip().lower()] = v.strip()
                n = int(headers.get("content-length", 0))
                body = await reader.readexactly(n) if n else b""
                path = path.split("?")[0]
                if method == "POST" and path.endswith("/chat/completions"):
                    if self.upstream:
                        await self._proxy(json.loads(body), writer)
                    else:
                        await self._serve(json.loads(body), writer)
                else:
                    if path.endswith("/stats"):
                        out = json.dumps({"log": self.log, "max_inflight": self.max_inflight}).encode()
                    elif path.endswith("/reset"):
                        self.reset()
                        out = b"{}"
                    elif path.endswith("/models"):
                        out = json.dumps({"object": "list", "data": [{"id": "mock", "object": "model"}]}).encode()
                    else:
                        out = b"{}"
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                 + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass


async def serve(args) -> None:
    lat = LatencyModel(**json.loads(args.latency)) if args.latency else None
    srv = MockServer(args.seed, lat, args.tools_per_turn)
    srv.upstream, srv.upstream_model = args.upstream or None, args.upstream_model or None
    server = await asyncio.start_server(srv.handle, "127.0.0.1", args.port, backlog=4096)
    port = server.sockets[0].getsockname()[1]
    print(f"PORT {port}", flush=True)
    async with server:
        await server.serve_forever()


def _raise_nofile() -> None:
    """5000 concurrent sessions need many sockets; lift the soft fd limit."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError):
            pass


def main() -> None:
    _raise_nofile()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latency", default="")
    ap.add_argument("--tools-per-turn", type=int, default=1)
    ap.add_argument("--upstream", default="", help="proxy to a real server, e.g. http://localhost:11434/v1")
    ap.add_argument("--upstream-model", default="")
    args = ap.parse_args()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
