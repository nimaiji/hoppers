"""Workload definitions.  Pure data: no framework imports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

# Server latency presets (ms).  "none" measures framework overhead only.
LATENCY_FAST = {"ttft_ms": 20.0, "prefill_ms_per_1k": 8.0, "decode_ms_per_token": 0.5,
                "jitter_sigma": 0.15, "slots": 32}


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    sessions: int = 100
    turns: int = 1  # LOOKUP turns per session
    recall: bool = False  # add a final RECALL turn (history-fidelity check)
    roles: int = 1
    tools_per_turn: int = 1
    concurrency: int | None = None  # max sessions in flight; None = all at once
    instr_words: int = 40  # shared agent-instruction padding
    session_words: int = 10  # per-session instruction padding
    tool_ms: float = 0.0
    tool_fail_rate: float = 0.0
    latency: dict | None = None  # None = zero-latency server
    warmup_sessions: int = 4
    group: str = ""  # scaling group
    x: float = 0.0  # scaling variable
    fw_opts: dict = field(default_factory=dict)  # per-framework knobs, e.g. {"batch_size": 8}

    @property
    def turns_total(self) -> int:
        return self.sessions * (self.turns + (1 if self.recall else 0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        return cls(**d)


def _s(**kw) -> Scenario:
    return Scenario(**kw)


REGISTRY: dict[str, Scenario] = {}


def _reg(s: Scenario) -> Scenario:
    REGISTRY[s.name] = s
    return s


# --- core cross-framework scenarios ---------------------------------------
_reg(_s(name="overhead-fanout",
        description="200 independent one-turn sessions, zero-latency server: pure framework overhead",
        sessions=200))
_reg(_s(name="npc-burst",
        description="Game case: 200 NPC sessions decide at once (1 tool call each), realistic latency",
        sessions=200, tool_ms=5, latency=LATENCY_FAST))
_reg(_s(name="multiturn",
        description="50 sessions x 6 turns then a recall turn: history growth + fidelity",
        sessions=50, turns=6, recall=True, tool_ms=2, latency=LATENCY_FAST))
_reg(_s(name="research-longctx",
        description="Research case: 100 items sharing a 1500-word instruction; prefix-cache sensitive",
        sessions=100, instr_words=1500, session_words=60, tool_ms=2, latency=LATENCY_FAST))
_reg(_s(name="multitool",
        description="3 parallel tool calls per turn, 100 sessions",
        sessions=100, tools_per_turn=3, tool_ms=10, latency=LATENCY_FAST))
_reg(_s(name="tool-errors",
        description="20% of tool calls fail: error handling path",
        sessions=100, tool_fail_rate=0.2, tool_ms=2, latency=LATENCY_FAST))
_reg(_s(name="multirole",
        description="5 roles, 150 sessions round-robin (different agents/instructions)",
        sessions=150, roles=5, tool_ms=2, latency=LATENCY_FAST))
_reg(_s(name="bounded-pool",
        description="500 sessions through a concurrency cap of 32 (closed loop)",
        sessions=500, concurrency=32, tool_ms=2, latency=LATENCY_FAST))
for n in (10, 50, 200, 1000):
    _reg(_s(name=f"scale-n{n}", description=f"Scaling point: {n} concurrent sessions",
            sessions=n, tool_ms=2, latency={**LATENCY_FAST, "slots": 64},
            group="scale", x=float(n)))

# --- heavy-traffic stress (5000 sessions) ----------------------------------
_reg(_s(name="heavy-5000",
        description="Stress: 5000 sessions arrive at once (1 tool call each), realistic latency",
        sessions=5000, tool_ms=2, latency={**LATENCY_FAST, "slots": 64}, warmup_sessions=8))
_reg(_s(name="heavy-5000-capped",
        description="Stress: 5000 sessions through a 256-session concurrency cap",
        sessions=5000, concurrency=256, tool_ms=2, latency={**LATENCY_FAST, "slots": 64},
        warmup_sessions=8))
_reg(_s(name="heavy-5000-multiturn",
        description="Stress: 5000 sessions x 3 turns + recall, 256 cap: history growth under load",
        sessions=5000, turns=3, recall=True, concurrency=256, tool_ms=2,
        latency={**LATENCY_FAST, "slots": 64}, warmup_sessions=8))

SUITES: dict[str, list[str]] = {
    "smoke": ["overhead-fanout", "npc-burst"],
    "standard": ["overhead-fanout", "npc-burst", "multiturn", "research-longctx",
                 "multitool", "tool-errors", "multirole", "bounded-pool"],
    "scaling": ["scale-n10", "scale-n50", "scale-n200", "scale-n1000"],
}
SUITES["heavy"] = ["heavy-5000", "heavy-5000-capped", "heavy-5000-multiturn"]
SUITES["full"] = SUITES["standard"] + SUITES["scaling"]


def resolve(names: str | list[str], overrides: dict | None = None) -> list[Scenario]:
    if isinstance(names, str):
        names = SUITES.get(names) or [n for n in names.split(",") if n]
    out = []
    for n in names:
        if n not in REGISTRY:
            raise KeyError(f"unknown scenario {n!r}; known: {sorted(REGISTRY)}")
        s = REGISTRY[n]
        if overrides:
            s = replace(s, **overrides)
        out.append(s)
    return out


# --- text helpers shared by all adapters -----------------------------------
def agent_instruction(scn: Scenario, role: int) -> str:
    pad = " ".join(f"rule{i}" for i in range(scn.instr_words))
    return (
        f"You are role-{role}, a precise assistant. {pad}. "
        "When asked LOOKUP key=K, call the lookup tool with that key, then reply exactly "
        "'ANSWER key=K value=<value from the tool>'. When asked RECALL n=i, reply exactly "
        "'RECALLED key=<key of the i-th LOOKUP in this conversation>'."
    )


def session_instruction(scn: Scenario, sid: str) -> str:
    pad = " ".join(f"note{i}" for i in range(scn.session_words))
    return f"You are serving session {sid}. {pad}."


def turn_text(sid: str, t: int, recall: bool = False) -> tuple[str, str]:
    """Return ``(user_text, expected_key_or_tag)``."""
    tag = f"s{sid}t{t}"
    if recall:
        return f"RECALL n=1 tag={tag}", tag
    return f"LOOKUP key={tag}", tag
