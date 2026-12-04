# hopeval: evaluating Hoppers against the market

Answers one question: **is Hoppers faster, cheaper and as correct as the agent
frameworks people would otherwise use, and did my change make that better or
worse?** Everything lives in this directory; no library files are touched.

## What is compared

Contestants run the *same* workload against the *same* deterministic
OpenAI-compatible server, so the only variable is the framework:

| label | what it is |
|---|---|
| `hoppers` | this repo (working tree is **copied** into the run folder and hashed, so a run is reproducible even while others edit `src/`) |
| `raw` | hand-written asyncio+httpx tool loop: the floor. Anything a framework adds above it is overhead |
| `langgraph` | LangGraph prebuilt ReAct agent + ChatOpenAI |
| `openai_agents` | OpenAI Agents SDK (Chat Completions model) |
| `autogen` | AutoGen agentchat `AssistantAgent` |
| `crewai` | CrewAI single-agent Crew per turn (no chat history, so multi-turn scenarios are skipped) |

Each framework lives in its own venv (`envs/<name>`, built by `setup_envs.sh`;
their pins conflict). Versions are recorded in every report.

Hoppers-vs-Hoppers A/B (the original use case) is the same machinery:

```bash
# freeze a baseline of Hoppers however you like (a commit, or a copy of src/hoppers)
../.venv/bin/python bench.py run --contestants "new=hoppers@current" \
    --extra "base=hoppers@git:<rev>" --ref new --suite standard
# or a config A/B:  "hop-b8=hoppers:batch_size=8"
```

## Quick start

```bash
cd evals
./setup_envs.sh                               # once: competitor venvs
../.venv/bin/python bench.py list
../.venv/bin/python bench.py run --suite smoke --reps 10           # ~5 min
../.venv/bin/python bench.py run --suite standard --reps 15        # the real comparison
../.venv/bin/python bench.py run --suite full --reps 10            # + scaling sweep
../.venv/bin/python bench.py run --backend ollama --model llama3.1:8b \
    --scenarios overhead-fanout --real-sessions 12 --reps 5        # real model
../.venv/bin/python bench.py selftest                              # validate the suite
../.venv/bin/python bench.py report results/<run>                  # regenerate report
../.venv/bin/python -m pytest tests                                # unit tests of the stats
```

Output goes to `results/<run-id>/`: `report.md` (read this), `analysis.json`,
`trials.jsonl` (every trial, raw), `meta.json` (config, env, versions,
source hashes), `snapshots/` (exact Hoppers source that ran).
Exit code is 1 if a correctness gate fails or any trial crashes (usable in CI).
Add `--price 3,0.3,15` (USD per Mtok: uncached in, cached in, out) for a cost metric.

## Metrics

All numbers are per trial (one fresh subprocess), then compared across trials.

* **Throughput**: turns/s; wall time.
* **Latency**: end-to-end turn latency p50/p90/p99 (client side); *framework-added latency* =
  turn latency minus the server's own service + slot wait and the tool's own sleep.
  This is the cleanest number for "what does the framework itself cost".
* **Cost**: LLM calls/turn, prompt tokens/turn, uncached tokens/turn, prefix-cache hit rate
  (server-side accounting, identical for every framework; the mock models a vLLM-style block
  prefix cache, so prompt layouts that break prefix stability lose hits), optional USD.
* **Resources**: CPU ms/turn, peak RSS, event-loop lag p99 (blocking detector), import time, cold first turn.
* **Correctness (gate)**: exact-match of every final answer against an independently computed
  expectation. Includes a RECALL turn that only passes if conversation history survives, tool
  failures routed back to the model, parallel tool calls, per-session isolation. Crashed turns counted.
* **Scaling**: exponent b of wall time ~ N^b over N = 10..1000 sessions.

Time to first token is intentionally not a cross-framework metric (most frameworks do not
stream by default); Hoppers' own `TurnRecord` exposes it for Hoppers-only studies.

## Scenarios

`overhead-fanout` (zero-latency server: pure framework cost), `npc-burst` (game: 200 NPCs decide
at once), `multiturn` (history growth + recall), `research-longctx` (1500-word shared prefix, cache
sensitive), `multitool` (3 parallel tools), `tool-errors` (20% failures), `multirole`,
`bounded-pool` (concurrency cap), `scale-n{10,50,200,1000}`. Defined in `hopeval/scenarios.py`.

## Method (why you can trust a verdict)

* **Isolation**: one subprocess per trial and a fresh mock server per trial; `PYTHONHASHSEED` fixed;
  `hoppers.__file__` and framework versions recorded to prove which code ran.
* **Control**: seeded workload and latency jitter (jitter is keyed by request content, not arrival
  order); temperature 0; identical instructions, tools and prompts for every framework.
* **Noise**: warmup trials discarded; contestants run in *randomised order per repetition* (cancels
  drift and position effects); strictly one trial at a time; load average recorded.
* **Statistics** (`hopeval/stats.py`, numpy only): paired by repetition; effect = relative change with
  a 95% bootstrap CI (10k resamples); p from an exact sign-flip permutation test on per-rep log ratios
  (min attainable p with n reps is 2/2^n, so n >= 6 is needed at all); Holm correction over the 3
  pre-declared primary metrics (throughput, latency p50/p99); other metrics are secondary, raw p.
* **Practical significance**: a verdict needs the whole CI beyond a margin (5% timing, 1% tokens):
  `better/worse` = CI past margin and significant; `equivalent` = CI inside the margin;
  `slightly` = significant but under margin; `inconclusive` = more reps needed.
* **Self-validation**: `selftest` runs A/A (identical code; must flag nothing) and an injected +5 ms
  regression (must be detected), and `tests/` checks the statistics against known values and a
  false-positive-rate simulation.

## Real backend (Ollama)

`--backend ollama` makes the mock server a transparent proxy to a real OpenAI-compatible server,
with the same per-call accounting, so frameworks stay comparable. Real models are non-deterministic
and slow; use few sessions, more reps, and read `exact_match` as a *model-plus-framework* quality
signal. Small models (llama3.2) often fail the tool protocol; `llama3.1:8b` or larger is recommended.

## Known limitations

* The mock server and the framework share one machine; they compete for CPU equally for all
  contestants, but absolute numbers are machine-specific. Compare ratios, and run on an idle machine.
* Frameworks differ in defaults (non-streaming vs streaming, retries, tracing). Adapters use each
  framework's idiomatic path with tracing/telemetry off; see `hopeval/adapters/`. Adapter fairness
  reviews and PRs are welcome: if a competitor is configured sub-optimally the comparison is unfair.
* CrewAI has no chat-history API, so it only runs single-turn scenarios, and its tools are sync.
* Adding a framework: write `hopeval/adapters/<name>.py` with `Adapter.setup/new_session/run_turn/close`.
