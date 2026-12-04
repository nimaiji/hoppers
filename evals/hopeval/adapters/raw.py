"""Floor: hand-written asyncio tool loop over a minimal keep-alive HTTP/1.1 client.

No framework and no httpx (httpcore's pool does O(connections x pending) work,
which would make the floor slower than the frameworks).  Anything a framework
adds above this is its overhead; a framework that beats it found something.
"""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlparse

from ..scenarios import agent_instruction, session_instruction

DIST = "hoppers"  # placeholder: no third-party dependency
MODULE = "asyncio"


class _Http:
    def __init__(self, base_url: str, max_conns: int = 64):
        u = urlparse(base_url)
        self.host, self.port, self.path = u.hostname, u.port, u.path.rstrip("/")
        self.sem = asyncio.Semaphore(max_conns)
        self.idle: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []

    async def post(self, route: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        req = (f"POST {self.path}{route} HTTP/1.1\r\nHost: {self.host}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
        async with self.sem:
            r, w = self.idle.pop() if self.idle else await asyncio.open_connection(self.host, self.port)
            try:
                w.write(req)
                await w.drain()
                status = await r.readline()
                n = 0
                while True:
                    h = await r.readline()
                    if h in (b"\r\n", b""):
                        break
                    if h.lower().startswith(b"content-length:"):
                        n = int(h.split(b":")[1])
                data = await r.readexactly(n)
                if b" 200 " not in status:
                    raise RuntimeError(status.decode().strip())
                self.idle.append((r, w))
                return json.loads(data)
            except BaseException:
                w.close()
                raise

    async def close(self):
        for _r, w in self.idle:
            w.close()


class Adapter:
    async def setup(self, scn, base_url, tools, seed):
        self.scn, self.tools = scn, tools
        self.http = _Http(base_url + "/v1")
        self.tool_spec = [{"type": "function", "function": {
            "name": "lookup", "description": "Look up the value stored for a key.",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                           "required": ["key"]}}}]

    async def new_session(self, sid, role):
        return [{"role": "system", "content":
                 agent_instruction(self.scn, role) + "\n" + session_instruction(self.scn, sid)}]

    async def run_turn(self, history, text):
        history.append({"role": "user", "content": text})
        for _ in range(6):
            data = await self.http.post("/chat/completions", {
                "model": "mock", "messages": history, "tools": self.tool_spec, "temperature": 0})
            msg = data["choices"][0]["message"]
            history.append(msg)
            calls = msg.get("tool_calls")
            if not calls:
                return msg.get("content") or ""
            outs = await asyncio.gather(*(
                self.tools.lookup(**json.loads(c["function"]["arguments"])) for c in calls))
            for c, o in zip(calls, outs):
                history.append({"role": "tool", "tool_call_id": c["id"], "content": o})
        return ""

    async def close(self):
        await self.http.close()
