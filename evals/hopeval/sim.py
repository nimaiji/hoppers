"""Shared simulation pieces: latency model, token accounting, prefix cache."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass

BLOCK = 16  # tokens per prefix-cache block


@dataclass
class LatencyModel:
    """Simulated inference server.  Times in milliseconds."""

    ttft_ms: float = 20.0
    prefill_ms_per_1k: float = 8.0  # per 1000 uncached prompt tokens
    decode_ms_per_token: float = 0.5
    jitter_sigma: float = 0.15
    slots: int = 8
    batch_overhead_ms: float = 1.0
    time_scale: float = 1.0

    def times(self, jitter: float, uncached: int, out_tokens: int) -> tuple[float, float]:
        """``(ttft_s, decode_s)`` for one request."""
        ttft = (self.ttft_ms + self.prefill_ms_per_1k * uncached / 1000.0) * jitter
        dec = self.decode_ms_per_token * out_tokens * jitter
        return ttft * self.time_scale / 1000.0, dec * self.time_scale / 1000.0


class PrefixCache:
    """vLLM-style block-hash prefix cache with optional LRU capacity."""

    def __init__(self, capacity_blocks: int | None = None) -> None:
        self.capacity = capacity_blocks
        self._blocks: OrderedDict[int, None] = OrderedDict()

    def lookup_and_insert(self, tokens: list[str]) -> int:
        chain, hit, hitting = 0, 0, True
        for b in range(len(tokens) // BLOCK):
            chain = hash((chain, tuple(tokens[b * BLOCK : (b + 1) * BLOCK])))
            if hitting and chain in self._blocks:
                hit += BLOCK
                self._blocks.move_to_end(chain)
            else:
                hitting = False
                self._blocks[chain] = None
                if self.capacity is not None and len(self._blocks) > self.capacity:
                    self._blocks.popitem(last=False)
        return hit

    def clear(self) -> None:
        self._blocks.clear()


def tokens_of(messages: list[dict]) -> list[str]:
    toks: list[str] = []
    for m in messages:
        toks.append(f"<{m['role']}>")
        toks.extend(m["content"].split())
        for tc in m.get("tool_calls") or []:
            toks.append(f"<call:{tc['name']}:{json.dumps(tc['args'], sort_keys=True)}>")
    return toks
