<div align="center">

# 🐇 Hoppers

**A small, fast Python library for running many LLM agents at once.**

Sessions hop through queues, agents answer, tools act, memory reads and writes at the edges.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/built%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![No agent framework](https://img.shields.io/badge/framework-none%20(plain%20httpx)-2ea44f)](#design)
[![Providers](https://img.shields.io/badge/providers-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Gemini%20%C2%B7%20local-blue)](#providers)

</div>

Hoppers is for places where many actors have to decide quickly: games, where every NPC is a
session, and research, where many independent items are in flight at once. It owns the runtime
loop and the prompt layout, so it stays small and adds very little time on top of the model call.

## Highlights

- **Sessions as the unit of work.** A session carries its own history and moves through queues
  by value, with exclusive ownership. Thousands can be in flight on one event loop.
- **Fast by default.** Pooled HTTP connections, streaming, prefix-cache-friendly prompts, and
  per-turn timing (queue wait, time to first output, tool latency, tokens) built in.
- **Batching.** The `bulk` profile sends sessions already waiting on the same agent in one call.
- **Any model.** OpenAI, Anthropic, Gemini, and any OpenAI-compatible server (Ollama, vLLM, SGLang).
- **Pluggable queues.** An in-process asyncio queue by default, or a ZeroMQ broker with the same
  interface when workers live in other processes.
- **Roles and handoffs.** A session can change role mid-conversation (guard to merchant).
- **Tools in one decorator.** `@hop.tool` turns a function into a tool, and `hoppers.toolchain`
  ships a set of ready-made ones.
- **Long-term memory.** `Memory` over a swappable `MemoryStore`, with optional embeddings.
- **Response cache.** `CachedChatModel` skips repeated prompts for deterministic research runs.
- **Live dashboard.** `hoppers.visualization.serve` shows the queue graph, sessions, and latency.
- **Production tools.** `hoppers serve` runs an App as an HTTP service, `hoppers deploy` ships it
  to Docker, Compose or Kubernetes, and observers give logs, OpenTelemetry, cost tracking, budgets and a circuit breaker.
- **Connectors.** `hoppers.integrate` gives agents tools for Telegram, Slack, email, WhatsApp,
  Instagram, Discord, SMS, Google Drive and Calendar, and Notion, and lets people chat with an agent from them.
- **Light.** Four runtime dependencies: `pyzmq`, `pyyaml`, `httpx`, `sniffio`.

## Install

Hoppers needs Python 3.12 or newer. Install it from [PyPI](https://pypi.org/project/hoppers/):

```bash
uv add hoppers
```

Or with pip:

```bash
pip install hoppers
```

Optional extras for the built-in toolchain:

```bash
uv add "hoppers[toolchain]"    # everything below
uv add "hoppers[web]"          # CSS selectors in fetch_url
uv add "hoppers[pdf]"          # markdown_to_pdf, read_pdf

pip install "hoppers[toolchain]"
pip install "hoppers[web]"
pip install "hoppers[pdf]"
```

```bash
uv add "hoppers[serve]"        # hoppers serve and deployment images
uv add "hoppers[otel]"         # OpenTelemetry traces and metrics
```

To work on this repository, clone it and use `uv sync`. See [Development](#development).

## Quick start

```python
import asyncio
import hoppers as hop

llm = hop.connect_llm("openai", api_key=KEY, model="gpt-4o")

@hop.tool
def speak(text: str) -> str:
    """Say something out loud."""
    return f"said: {text}"

@hop.tool
def move(place: str) -> str:
    """Move to a place: gate, market or tavern."""
    return f"moved to {place}"

guard = hop.Agent("You are a town guard.", llm=llm)
merchant = hop.Agent("You are a market merchant.", llm=llm)

async def main():
    async with hop.App(
        agents={"guard": guard, "merchant": merchant},
        tools=[move, speak],
    ) as app:
        npc = app.session("npc-17", role="guard", instruction="Keeps watch at the north gate")

        result = await app.submit(npc, "A stranger approaches")

        # or watch it happen:
        async for event in app.stream(npc, "A stranger approaches"):
            print(event)

asyncio.run(main())
```

### Providers

```python
hop.connect_llm("openai", api_key=KEY, model="gpt-4o")
hop.connect_llm("anthropic", api_key=KEY, model="...")
hop.connect_llm("google", api_key=KEY, model="...")
hop.connect_llm("local", base_url="http://localhost:11434/v1", model="llama3.1:8b")  # Ollama etc.
hop.connect_llm("vllm", model="...")      # http://localhost:8000/v1
hop.connect_llm("sglang", model="...")    # http://localhost:30000/v1
```

### Tuning for your workload

```python
# Games and chat: lowest latency per turn (the default)
hop.App(agents=..., profile="interactive")   # one call per session, up to 64 in flight

# Research and bulk jobs: highest throughput
hop.App(agents=..., profile="bulk")          # batches of up to 32, up to 256 in flight

# Several machines or processes
hop.App(agents=..., queue="zmq")             # ZeroMQ broker, same put/get behaviour
```

Explicit arguments (`batch_size`, `batch_wait`, `concurrency`, `tool_concurrency`) always win
over the profile. `ready=` lets a session wait on its dependencies without holding a slot, so
one NPC can run ahead as soon as its neighbours catch up instead of waiting for a global tick.

## Built-in tools

`hoppers.toolchain` gives agents ready-made tools. Each group is a small class and `.tools()`
returns ordinary `hop.Tool` objects, so they work anywhere a tool does.

```python
from hoppers import toolchain

tools = toolchain.default_tools("./workspace")                 # safe set, no shell
tools += toolchain.ShellTools("./workspace", allow_execution=True,
                              allowed_commands=["python", "git"]).tools()
tools += toolchain.KeyValueStore().tools()                     # notes shared between agents

app = hop.App(agents={"researcher": agent}, tools=tools)
```

| Group | Tools |
| --- | --- |
| `FileTools(root)` | `read_file` `write_file` `edit_file` `list_dir` `find_files` `grep` |
| `ShellTools(root)` | `run_command` `run_python` (opt-in) |
| `WebTools()` | `fetch_url` (text, links, CSS selector) |
| `HttpTools(allowed_hosts=...)` | `http_request` |
| `SearchTools(backend)` | `web_search` (DuckDuckGo, Brave, Tavily) |
| `PdfTools(root)` | `markdown_to_pdf` `read_pdf` |
| `DataTools(root)` | `read_csv` `csv_stats` `json_query` |
| `CalcTools()` | `calculate` `roll_dice` |
| `ClockTools(now=...)` | `current_time` `convert_time` `add_time` |
| `KeyValueStore()` | `kv_set` `kv_get` `kv_list` `kv_delete` |

Safety is the default: paths cannot escape their root, shell and Python execution are off until
you enable them, network tools refuse private and loopback addresses, and the calculator parses
arithmetic with `ast` instead of `eval`. These are guard rails, not a sandbox. Run untrusted
models in a container. Details are in the [toolchain guide](src/hoppers/toolchain/README.md).

### Coding agents

`hoppers.code` is a harness for agents that write code. `CodeKit` bundles sandboxed file tools
(read, exact edit, multi-edit, undo), fast search (`grep` via ripgrep when installed, `glob`,
`outline`, `find_symbol`), git tools (`git_status`, `git_diff`, `apply_patch`, opt-in branch and
commit), GitHub tools (PRs, issues, checks; writes opt-in), a plan-first gate, a todo list, and a
`TaskBoard` that several agents claim work from. No extra install is needed.

```python
from hoppers.code import CodeKit, TaskBoard

kit = CodeKit("./project", agent="writer", plan="review", board=TaskBoard("board.db"))
tools, prompt = kit.tools(), kit.instructions()
kit.plan.approve()                      # you approve the agent's plan before it edits
```

For bigger projects it adds verify-before-done checks (`CommandCheck`), one git branch per task (`Worktrees`), diff review by a second model (`review_task`), a project map, a loop guard, resumable runs, and commands in a Docker container (`DockerTools`).

Details are in the [code guide](src/hoppers/code/README.md).

## Running in production

### Serve an App over HTTP

```bash
pip install "hoppers[serve]"
hoppers serve myproject.agents:app --port 8000 --json-logs
```

`myproject.agents:app` is a Hoppers `App`, or a function that returns one.

| Endpoint | What it does |
| --- | --- |
| `POST /v1/sessions/{id}/turns` | Body `{"input": "..."}`. Returns the reply as JSON, or Server-Sent Events with `Accept: text/event-stream`. `role` and `instruction` in the body set up a new session. An `Idempotency-Key` header replays a stored answer. |
| `GET /healthz`, `GET /readyz` | Liveness, and readiness (503 while shutting down). |
| `GET /metrics` | Prometheus text format: turns, in-flight turns, latency, tokens, queue wait, tool failures, sessions. |

#### Management API

With `--admin-token TOKEN` (or `HOPPERS_ADMIN_TOKEN`) the service also serves a management API under
`/v1/admin`, built with FastAPI (the `serve` extra installs it). Every route needs
`Authorization: Bearer TOKEN`; without a token none of them exist.

| Endpoint | What it does |
| --- | --- |
| `GET /v1/admin/info`, `/config`, `/stats` | Version, roles and counts; limits and store types (no secrets); the `/metrics` counters as JSON. |
| `GET /v1/admin/agents`, `/tools`, `/queues` | Roles with instructions and model, tools with JSON schemas, queue depths and waiting sessions. |
| `POST /v1/admin/drain`, `/resume` | Fail `/readyz` and refuse new turns so a load balancer drains the replica, and undo it. |
| `GET /v1/admin/sessions`, `GET`/`DELETE /v1/admin/sessions/{id}` | List, read (with history) and delete sessions. |
| `GET`/`POST /v1/admin/memory/{id}` | Search (`?query=&k=`) and add to long-term memory. |
| `POST /v1/admin/swarms`, `GET /v1/admin/swarms[/{id}]`, `GET .../events`, `POST .../cancel` | Start a swarm on the service's roles (`{"goal": "...", "budget": {"max_tokens": 200000}}`), watch it (status, tasks, outcome, SSE progress) and cancel it. |
| `GET /v1/admin/openapi.json` | The OpenAPI schema of the service. |

Snapshot and restore are at `/v1/snapshot` with the same token (below).

On shutdown the service stops accepting turns, lets running ones finish (30 seconds by default,
`--grace`), then closes the App. By default sessions live in the memory of one process, so with
several replicas route each session id to the same replica. Add `--session-db sessions.db`
(optionally `--session-ttl SECONDS`) to keep sessions in SQLite instead: they survive restarts, and
replicas sharing the file can serve any session (see Long sessions below).

### Long sessions

By default a session's history grows without limit. Give the App a policy to bound it:

```python
app = hop.App(
    {"npc": agent},
    memory=hop.Memory(hop.SQLiteMemoryStore("memory.db")),   # durable, capped per session
    memory_policy=hop.TokenBudget(
        8_000,                                   # tokens of history plus summary
        hop.LLMSummarizer(hop.connect_llm("openai", model="gpt-4.1-mini")),
    ),
)
```

When a session passes the budget, old tool results are clipped, then the oldest messages are folded
into `session.short_memory` by the summarizer and also written to long-term memory. A tool call is
never separated from its result, and a failing summarizer leaves the history untouched. Folding
happens once and drops far below the budget, so the prompt prefix stays cacheable between folds.
`hop.Compacting` (a message count) also accepts an `async` summarizer.

To keep sessions outside the process, use a `SessionStore` (`hop.SQLiteSessionStore(path, ttl=...)`,
or your own): `await store.load(id)` before a turn and `await store.save(session)` after.
A save fails with `hop.SessionConflict` if another process saved the session in between.

### Snapshots

A snapshot saves a service's state to one file and loads it back, like a database dump: the sessions
(history, short memory), long-term memory, and any extra stores you name, such as a `KeyValueStore`.

```python
snap = await hop.snapshot(app, sessions=store, extras={"kv": kv})   # store, or a dict of sessions
snap.save("backup.hsnap")                                          # gzip JSON with a checksum

await hop.restore(hop.Snapshot.load("backup.hsnap"), app, sessions=store, extras={"kv": kv})
```

`restore` replaces what is there by default (`replace=False` merges, snapshot wins on a clash) and checks
everything first: a damaged file, a newer format, or a session whose role the App does not have
fails before anything changes. Restored sessions in a `SQLiteSessionStore` start at version 1, so a
process holding an older copy gets `SessionConflict`. Stores need `export_all()` and
`import_all(data, replace=)`; the built-in session, memory and key-value stores have them.

With `hoppers serve --admin-token TOKEN` (or `HOPPERS_ADMIN_TOKEN`), the service gets
`GET /v1/snapshot` (download) and `PUT /v1/snapshot?mode=replace|merge` (load), both with
`Authorization: Bearer TOKEN`. Without a token these routes do not exist. While one runs, new turns get
503 and running turns finish first (`?wait=SECONDS`, default 30; 503 if they do not), so the file is
consistent. From Python, `service.snapshot()` and `service.restore(snap)` do the same. Extra stores
go in `create_service(app, extras={"kv": kv})`.

```bash
hoppers snapshot --url http://localhost:8000 --token $T -o backup.hsnap
hoppers restore backup.hsnap --url http://localhost:8000 --token $T

# straight from the data files (stop the service before restoring)
hoppers snapshot --session-db sessions.db --memory-db memory.db --kv kv.json -o backup.hsnap
hoppers restore backup.hsnap --session-db sessions.db --memory-db memory.db --kv kv.json
```

Not included: the idempotency cache, metrics, and queue contents. Long-term memory vectors are kept
as they are, so restore into an App that uses the same embedder.

### Goal-driven swarms

When many agents work toward one goal (a literature review, a hypothesis, "is this theory peer-reviewed?"), `hop.Swarm` adds a supervisor above the queues. It plans the tasks, runs them in parallel, watches cost, deadline and failures, drops duplicate work, checks that the work stays on the goal, and decides when the goal is met.

```python
swarm = hop.Swarm(
    "Is theory X peer-reviewed? Cite sources.",
    workers={"researcher": hop.Agent("Find evidence. Cite as [@id].", llm=llm)},
    supervisor=hop.Agent("You supervise a research swarm.", llm=strong_llm),  # optional
    budget=hop.Budget(max_cost=5, prices=PRICES),
    done_when="every claim has a citation",
    max_agents=16,
)
outcome = await swarm.run()      # outcome.status, .answer, .citations, .tasks, .spend, .notes
```

For research there is a ready-made preset and a command. `hop.research_swarm(goal, llm, supervisor_llm=...)` gives you researchers that search and read the web and checkers that verify each quote against its source, with citations as `[@url]`. From the shell:

```bash
export ANTHROPIC_API_KEY=...
hoppers swarm run "Is theory X peer-reviewed?" --provider anthropic --model MODEL \
  --supervisor-model BIGGER_MODEL --max-cost 2 --price-in 3 --price-out 15 --max-agents 8
```

A swarm must have a limit: `--max-tokens`, or `--max-cost` with your prices. Progress goes to stderr and the answer to stdout (`--json` prints the whole outcome).

The supervisor also watches for wasted effort and measures progress. It compares what running tasks actually do (searches and fetches) and cancels a task that mostly repeats an earlier one, pointing its dependents at the earlier task; finished tasks that cite mostly the same sources are reported in `outcome.overlap`. The plan includes a few criteria that together mean the goal is answered, and every review scores each one as covered, partial or missing. `outcome.progress` holds the score and its history against cost. When every criterion is covered the swarm finishes early and skips the remaining tasks; when `patience` reviews in a row bring no gain, the supervisor pivots: it says why the approach is failing, drops the rest of the plan and sets a different one (another angle, kind of source or wording) that must not repeat what was tried. After `max_pivots` pivots, or when most of the budget is spent, it stops as `partial`. Pivots are in `outcome.progress["pivots"]`. What a good pivot looks like depends on the goal, so pass `pivot_hints` ("switch from blogs to papers", "recheck the disputed value with code") and the supervisor sees them in every review and pivot.

Every supervisor decision is recorded in `swarm.decisions`: the state it saw (tasks, results, coverage, spend), the prompt and reply, and what was applied (tasks added or cancelled, finish, pivot). `swarm.trajectory(reward=...)` returns the whole run as one JSON-safe record with a reward you assign, ready to append to a JSONL file for evaluating or training a supervisor later. Turn it off with `record_decisions=False`.

```python
out = await swarm.run()
with open("decisions.jsonl", "a") as f:
    f.write(json.dumps(swarm.trajectory(reward=1.0 if is_correct(out.answer) else 0.0)) + "\n")
```

Read progress with `async for ev in swarm.events()` while `run()` is a task, or `swarm.status()` at any time. `swarm.state()` is JSON; pass it as `state=` to resume. An unfinished swarm returns `partial` or `stopped` with notes rather than raising. The supervisor has no tools and can only add, cancel, redirect, finish or stop tasks, inside your budget and `max_agents`.

### Connectors

`hoppers.integrate` works in two directions, and each is optional per service.

```python
from hoppers import integrate as ig

# 1. Tools: give an agent actions it can call.
tools = (
    ig.SlackTools(allow_send=True, recipients=["C0123"]).tools()
    + ig.EmailTools("me@gmail.com", app_password, provider="gmail").tools()
)

# 2. Channels: let people reach the agent. Each chat gets its own session.
router = ig.Router(
    app,
    [ig.TelegramChannel(), ig.SlackChannel()],
    allow={"telegram": ["alice"], "slack": "*"},
)
router.serve(port=8080)              # or router.mount(hoppers_service) next to hoppers serve
```

Services: `TelegramTools`, `SlackTools`, `EmailTools`, `WhatsAppTools`, `InstagramTools`,
`DiscordTools`, `TwilioTools` (SMS), `DriveTools`, `CalendarTools` and `NotionTools`; channels
exist for the messaging ones. Reading is on and writing is off: anything that sends, posts or
uploads needs `allow_send=True` or `allow_write=True`, and `recipients=[...]` limits where
messages may go. `Router` requires an `allow` list (or `open=True`), drops duplicate deliveries,
rate limits each chat and verifies webhook signatures. Credentials come from arguments or
environment variables and never show up in errors.

Set up credentials from the terminal; values are saved to `.env` (which is added to `.gitignore`):

```bash
hoppers integrate                    # pick a connector from a menu
hoppers add telegram                 # or name one
hoppers integrate list               # which connectors are configured
```

Everything is plain HTTP, so tools need no extra install; webhooks need `hoppers[serve]`.
See the [connector guide](src/hoppers/integrate/README.md).

### Deploy

Pick an environment, then deploy. Docker, Compose and Kubernetes are built in. They shell out to
your own `docker` and `kubectl`, so there are no extra SDKs and no stored credentials.

```python
from hoppers.deploy import Docker

target = Docker(app="myproject.agents:app", secrets=("OPENAI_API_KEY",))
print(target.plan())     # files and commands, nothing is changed
target.deploy()          # shows the plan, asks to confirm, builds and runs
```

```bash
hoppers deploy plan   compose    myproject.agents:app
hoppers deploy up     kubernetes myproject.agents:app --namespace prod --registry ghcr.io/me --secret OPENAI_API_KEY
hoppers deploy status kubernetes myproject.agents:app --namespace prod
```

`render` writes plain files (Dockerfile, `compose.yml`, `k8s.yaml`) you can read and commit. Secret
values are read from your environment when you deploy and are never written to those files.

### Monitor

```python
from hoppers.otel import OTelObserver   # pip install "hoppers[otel]"

app = hop.App(
    agents,
    observers=[
        hop.LoggingObserver(),                                      # structured logs
        hop.CostTracker({"gpt-4o": hop.Price(input=2.5, output=10)}),  # tokens and cost
        OTelObserver(),                                             # traces and metrics
    ],
)
```

Observers see every turn, model call and tool call. One that raises is logged and skipped, so it
never breaks a turn. Write your own by subclassing `hop.Observer`. Message text and tool arguments
are never logged or traced. Prices are yours to supply, because they change.

### Limits and failures

```python
app = hop.App(
    agents,
    budget=hop.Budget(max_cost=5.0, max_session_tokens=50_000,
                      prices={"gpt-4o": hop.Price(input=2.5, output=10)}),
    circuit_breaker=hop.CircuitBreaker(failure_threshold=5, reset_after=30),
)
```

A turn that would pass a limit fails with `BudgetExceeded`; other sessions carry on. After repeated
failures a model connection is refused with `CircuitOpen` and probed again after `reset_after`
seconds. The HTTP layer already retries with backoff and honours `Retry-After`.

### Help for your coding agent

```bash
hoppers install skills                  # asks which agent you use
hoppers install skills --agent claude-code --agent cursor
```

Installs a short Hoppers guide where Claude Code, Cursor, Windsurf, Codex, GitHub Copilot or Gemini CLI
read project instructions. Shared files such as `AGENTS.md` only get a marked block, and
`--uninstall` removes it.

## Performance

Hoppers ships with `evals/`, a benchmark harness that runs the same workload through Hoppers and
other agent frameworks against one deterministic OpenAI-compatible server, so the framework is
the only variable. Each trial is a fresh subprocess, contestants run in randomised order, and
differences are judged with paired bootstrap confidence intervals. See
[evals/README.md](evals/README.md) for the method.

Run `market-standard-2`: 8 repetitions per scenario, 0 crashed trials, every answer exact-match
correct. Throughput in turns per second, higher is better (median):

| Scenario | Hoppers | AutoGen | OpenAI Agents SDK | LangGraph |
| --- | ---: | ---: | ---: | ---: |
| Pure framework overhead (zero-latency server) | **582** | 381 | 296 | 288 |
| 200 NPCs deciding at once | **481** | 367 | 310 | 275 |
| Multi-turn with history recall | **505** | 231 | 207 | 191 |
| Long shared context | **434** | 333 | 289 | 261 |
| Three parallel tools per turn | **427** | 298 | 240 | 218 |

- Among the frameworks, Hoppers has the highest throughput and lowest latency in every scenario
  above, using about half the CPU per turn and 2x to 3x less memory than LangGraph.
- Against a hand-written asyncio loop (`raw`), Hoppers is slower: that loop is the floor and
  Hoppers adds roughly 1.5 to 2 ms of CPU per turn for sessions, queues, batching and measurement.
  The evaluation includes it so the cost of the framework layer stays visible.
- In a 5,000-session run (5 repetitions, too few for a significance verdict), Hoppers finished
  about 3.4x faster than AutoGen with under a third of its memory.
- Numbers come from one machine with a mock model server. Compare the ratios, not the absolute
  values, and rerun `evals/` on your hardware.

## Live dashboard

```python
from hoppers.visualization import serve

async with hop.App(...) as app:
    async with serve(app, port=8765) as url:
        print(f"Dashboard: {url}")
        ...  # submit sessions here
```

It shows the queue graph, where each session is, worker occupancy, and rolling latency. It runs
on `localhost` and needs no extra dependencies.

## Design

- **Agents** hold instructions, a model connection, and a KV cache handle. They do not hold
  queues, tools, or memory.
- **Sessions** move by value through queues. Ownership is exclusive (`acquire` / `release`).
- **Queues** are in-process asyncio queues with aging priority by default. `queue="zmq"` uses a
  ZeroMQ broker with the same `put` / `get` behaviour, including across processes.
- **Batching.** `batch_size` above 1 sends sessions already waiting on the same agent in one LLM
  call. Replies return in order and each session continues on its own. A single waiting session
  still streams.
- **No framework underneath.** Model connections (`ChatModel` with OpenAI, Anthropic and Gemini
  adapters over plain HTTP), messages, tools, and memory are Hoppers' own classes. Hoppers owns
  the prompt layout and the runtime loop.
- **Measured.** Every turn records queue wait, time to first output, time to decision, tool
  latency, and tokens when the provider reports them (`TurnRecord`).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/hoppers/` | Package root: `llm`, `tools`, `memory`, `cache` |
| `src/hoppers/core/` | Agent, session, queue (memory and ZeroMQ), prompt policies, app, measurement |
| `src/hoppers/providers/` | OpenAI-compatible, Anthropic and Gemini adapters |
| `src/hoppers/toolchain/` | Built-in tools ([guide](src/hoppers/toolchain/README.md)) |
| `src/hoppers/visualization/` | Live dashboard |
| `src/hoppers/integrate/` | Connectors for messaging and productivity services ([guide](src/hoppers/integrate/README.md)) |
| `src/hoppers/code/` | Coding harness for agents ([guide](src/hoppers/code/README.md)) |
| `src/hoppers/sessions.py` | Session stores (memory, SQLite) |
| `src/hoppers/deploy/` | Docker, Compose and Kubernetes deployment helpers |
| `src/hoppers/serve.py`, `observe.py`, `otel.py`, `guard.py` | HTTP service, observers, OpenTelemetry, budgets and circuit breaker |
| `evals/` | Benchmark harness against other frameworks ([guide](evals/README.md)) |
| `tests/` | Pytest suite |

## Development

```bash
uv sync
uv run pytest
```

Tests use scripted fake models, so they need no network and no API keys.
