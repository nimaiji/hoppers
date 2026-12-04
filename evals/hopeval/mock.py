"""Deterministic mock LLM backend.

What it models
--------------
* **Behaviour** is a pure function of the prompt (never of timing), so every
  run with the same seed makes the same decisions: reproducible quality
  checks without network noise.
* **Token accounting**: whitespace tokens; a vLLM-style *block prefix cache*
  decides ``cached_tokens``.  Prompt-layout changes that break prefix
  stability therefore show up as a lower cache-hit rate.
* **Latency** (optional): TTFT = base + prefill * uncached tokens; decode per
  output token; seeded lognormal jitter keyed by request content (not arrival
  order); a finite number of server *slots*; sub-linear batch cost.  With
  latency off, the mock returns instantly so what is measured is Hoppers' own
  overhead.
* **Attribution**: every call logs its service time and slot wait, so the
  harness can separate time spent in the (simulated) server from time Hoppers
  itself added.

Protocol (shared with the real-model scenarios)
-----------------------------------------------
``LOOKUP key=K``   -> call tool ``lookup`` (``tools_per_turn`` times), then
                     reply ``ANSWER key=K value=V1,V2,...`` (``ERR`` for a
                     failed tool result).
``RECALL n=i``     -> reply ``RECALLED key=K`` where K is the key of the i-th
                     LOOKUP earlier in the conversation (tests history fidelity).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from . import compat, policy
from .sim import LatencyModel, PrefixCache, tokens_of
from .policy import value_for  # noqa: F401



@dataclass
class CallLog:
    key: str
    step: int
    service_s: float
    slot_wait_s: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    batch_n: int = 1


def _neutral(system: list[str], messages: list[Any]) -> list[dict]:
    out = [{"role": "system", "content": s} for s in system]
    for m in messages:
        out.append(
            {
                "role": {"agent": "assistant"}.get(m.author, m.author),
                "content": m.content,
                "tool_calls": [
                    {"name": t.name, "args": t.args, "id": t.id} for t in m.tool_calls
                ],
            }
        )
    return out


class MockChat(compat.chat_model_base()):  # type: ignore[misc]
    provider = "mock"

    def __init__(
        self,
        *,
        seed: int = 0,
        latency: LatencyModel | None = None,
        tools_per_turn: int = 1,
        cache_blocks: int | None = None,
        inject_overhead_ms: float = 0.0,
        name: str = "mock",
    ) -> None:
        super().__init__("mock-model", name=name)
        self.seed = seed
        self.latency = latency
        self.tools_per_turn = tools_per_turn
        self.cache = PrefixCache(cache_blocks)
        self.inject_overhead_ms = inject_overhead_ms
        self.log: list[CallLog] = []
        self._sem: asyncio.Semaphore | None = None

    # ------------------------------------------------------------------ policy
    def decide(self, prompt: Any) -> tuple[str, list[dict], str]:
        sys_, msgs = compat.prompt_parts(prompt)
        content, calls, key, _ = policy.decide(_neutral(sys_, msgs), self.tools_per_turn)
        return content, calls, key

    # ----------------------------------------------------------------- service
    def _account(self, prompt: Any, content: str, calls: list[dict]) -> dict:
        sys_, msgs = compat.prompt_parts(prompt)
        toks = tokens_of(_neutral(sys_, msgs))
        cached = self.cache.lookup_and_insert(toks)
        out = len(content.split()) + 4 * len(calls) + 1
        return {"prompt_tokens": len(toks), "cached_tokens": cached, "output_tokens": out}

    def _times(self, key: str, step: int, usage: dict) -> tuple[float, float]:
        """Return ``(ttft_s, decode_s)`` for one request."""
        lm = self.latency
        if lm is None:
            return 0.0, 0.0
        r = policy.rng_for(self.seed, key, step)
        jit = r.lognormvariate(0.0, lm.jitter_sigma)
        uncached = usage["prompt_tokens"] - usage["cached_tokens"]
        ttft = (lm.ttft_ms + lm.prefill_ms_per_1k * uncached / 1000.0) * jit
        decode = lm.decode_ms_per_token * usage["output_tokens"] * jit
        return ttft * lm.time_scale / 1000.0, decode * lm.time_scale / 1000.0

    def _step_of(self, prompt: Any) -> int:
        _s, msgs = compat.prompt_parts(prompt)
        return sum(1 for m in msgs if m.author == "agent")

    async def _acquire(self) -> float:
        lm = self.latency
        if lm is None:
            await asyncio.sleep(0)
            return 0.0
        if self._sem is None:
            self._sem = asyncio.Semaphore(lm.slots)
        t = time.perf_counter()
        await self._sem.acquire()
        return time.perf_counter() - t

    def _release(self) -> None:
        if self._sem is not None:
            self._sem.release()

    async def _inject(self) -> None:
        if self.inject_overhead_ms:
            # Synthetic regression for suite self-tests: a CPU-ish stall that
            # is *not* logged as service time, so it counts as Hoppers overhead.
            await asyncio.sleep(self.inject_overhead_ms / 1000.0)

    async def complete(self, prompt: Any, tools: Any = ()) -> Any:
        content, calls, key = self.decide(prompt)
        usage = self._account(prompt, content, calls)
        step = self._step_of(prompt)
        ttft, decode = self._times(key, step, usage)
        await self._inject()
        wait = await self._acquire()
        try:
            await asyncio.sleep(ttft + decode)
        finally:
            self._release()
        self.log.append(
            CallLog(key, step, ttft + decode, wait, usage["prompt_tokens"],
                    usage["cached_tokens"], usage["output_tokens"])
        )
        return compat.make_reply(content, calls, usage)

    async def stream(self, prompt: Any, tools: Any = ()) -> AsyncIterator[Any]:
        content, calls, key = self.decide(prompt)
        usage = self._account(prompt, content, calls)
        step = self._step_of(prompt)
        ttft, decode = self._times(key, step, usage)
        await self._inject()
        wait = await self._acquire()
        try:
            await asyncio.sleep(ttft)
            words = content.split()
            n_chunks = min(len(words), 4)
            if n_chunks:
                per = max(1, len(words) // n_chunks)
                pieces = [" ".join(words[i : i + per]) for i in range(0, len(words), per)]
                for piece in pieces[:-1]:
                    await asyncio.sleep(decode / len(pieces))
                    yield compat.make_chunk(text=piece + " ")
                await asyncio.sleep(decode / len(pieces))
                last = pieces[-1]
            else:
                await asyncio.sleep(decode)
                last = ""
        finally:
            self._release()
        self.log.append(
            CallLog(key, step, ttft + decode, wait, usage["prompt_tokens"],
                    usage["cached_tokens"], usage["output_tokens"])
        )
        reply = compat.make_reply(content, calls, usage)
        yield compat.make_chunk(text=last, reply=reply)

    async def batch(self, prompts: Any, tools: Any = ()) -> list[Any]:
        decided = [self.decide(p) for p in prompts]
        usages = [self._account(p, c, k) for p, (c, k, _key) in zip(prompts, decided)]
        times = [
            self._times(key, self._step_of(p), u)
            for p, (_c, _k, key), u in zip(prompts, decided, usages)
        ]
        lm = self.latency
        await self._inject()
        wait = await self._acquire()
        try:
            if lm is not None and times:
                # One batched forward pass: cost is the slowest prefill plus the
                # slowest decode, plus a small per-extra-item overhead.
                svc = (
                    max(t[0] for t in times)
                    + max(t[1] for t in times)
                    + lm.batch_overhead_ms * lm.time_scale / 1000.0 * (len(times) - 1)
                )
                await asyncio.sleep(svc)
            else:
                svc = 0.0
        finally:
            self._release()
        out = []
        for p, (c, k, key), u in zip(prompts, decided, usages):
            self.log.append(
                CallLog(key, self._step_of(p), svc, wait, u["prompt_tokens"],
                        u["cached_tokens"], u["output_tokens"], batch_n=len(prompts))
            )
            out.append(compat.make_reply(c, k, u))
        return out

    def reset(self) -> None:
        self.log.clear()
        self.cache.clear()
