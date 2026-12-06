"""``hoppers swarm run "goal"``: run a research swarm from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any

_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY"}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hoppers swarm run", description="Run a research swarm toward one goal.")
    p.add_argument("goal")
    p.add_argument("--provider", required=True, choices=sorted(_KEYS))
    p.add_argument("--model", required=True, help="model for the workers")
    p.add_argument("--supervisor-model", help="model for planning, review and writing (default: --model)")
    p.add_argument("--max-cost", type=float, help="stop at this cost; needs --price-in and --price-out")
    p.add_argument("--price-in", type=float, help="your currency per million input tokens")
    p.add_argument("--price-out", type=float, help="your currency per million output tokens")
    p.add_argument("--max-tokens", type=int, help="stop at this many tokens")
    p.add_argument("--max-agents", type=int, default=8)
    p.add_argument("--max-tasks", type=int, default=24)
    p.add_argument("--deadline", type=float, help="seconds")
    p.add_argument("--done-when", default="")
    p.add_argument("--search", default="duckduckgo", choices=["duckduckgo", "brave", "tavily"])
    p.add_argument("--json", action="store_true", help="print the whole outcome as JSON")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")
    return p


def main(argv: list[str], *, llm: Any = None, tools: Any = None) -> int:
    """``llm`` and ``tools`` are test hooks; the command line never passes them."""
    args = _parser().parse_args(argv)
    if args.max_cost is None and args.max_tokens is None:
        print("set --max-cost (with --price-in and --price-out) or --max-tokens: a swarm needs a limit", file=sys.stderr)
        return 2
    if args.max_cost is not None and (args.price_in is None or args.price_out is None):
        print("--max-cost needs --price-in and --price-out", file=sys.stderr)
        return 2

    import hoppers as hop
    from hoppers.swarm import research

    def connect(model: str) -> Any:
        if llm is not None:
            return llm
        key = os.environ.get(_KEYS[args.provider])
        if not key:
            raise SystemExit(f"set {_KEYS[args.provider]} in your environment")
        return hop.connect_llm(args.provider, model=model, api_key=key)

    prices = None
    if args.price_in is not None and args.price_out is not None:
        prices = {m: hop.Price(input=args.price_in, output=args.price_out)
                  for m in {args.model, args.supervisor_model or args.model}}
    budget = hop.Budget(max_cost=args.max_cost, max_tokens=args.max_tokens, prices=prices)
    swarm = research(
        args.goal, connect(args.model), supervisor_llm=connect(args.supervisor_model or args.model),
        tools=tools, search=args.search, budget=budget, done_when=args.done_when or
        "every claim in the answer has a [@url] citation from a checked finding",
        max_agents=args.max_agents, max_tasks=args.max_tasks, deadline=args.deadline,
    )

    async def go() -> Any:
        task = asyncio.create_task(swarm.run())
        async for ev in swarm.events():
            if not args.quiet:
                d = {k: v for k, v in ev.data.items() if k != "brief"}
                print(f"[{ev.kind}] {json.dumps(d)}", file=sys.stderr)
        return await task

    out = asyncio.run(go())
    if args.json:
        print(json.dumps(out.to_dict(), indent=2, default=str))
    else:
        print(out.answer)
        s = out.spend
        print(f"\nstatus: {out.status}  calls: {s['calls']}  tokens: {s['prompt_tokens'] + s['output_tokens']}  "
              f"cost: {s['cost']:.4f}  time: {s['elapsed']}s", file=sys.stderr)
        for n in out.notes:
            print(f"note: {n}", file=sys.stderr)
    return 0 if out.status in ("done", "partial") else 1
