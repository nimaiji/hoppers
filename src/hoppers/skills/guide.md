Hoppers is a small Python 3.12 library for running many LLM agents at once. Each unit of
work is a **session** that moves through queues, is answered by an **agent**, can call
**tools**, and may read long-term **memory**. Import it as `import hoppers as hop`.

## Core objects

- `hop.connect_llm(provider, api_key=..., model=...)`: providers are `"openai"`, `"anthropic"`,
  `"google"`, `"local"` (any OpenAI-compatible server, pass `base_url=`), `"vllm"`, `"sglang"`.
- `hop.Agent(instructions, llm=llm)`: instructions plus a model connection. It holds no tools,
  queues or memory.
- `@hop.tool`: turns a function into a tool. Type hints and the docstring become the schema,
  so write a one-line docstring that says what the tool does.
- `hop.App(agents={"role": agent}, tools=[...])`: the runtime loop. Use it with `async with`.
- `app.session(id, role=..., instruction=...)`: one actor or work item. It carries its own history.
- `await app.submit(session, text)` returns a `Result` (`.response`, `.reason`, `.record`).
- `app.stream(session, text)` yields `Event`s (`model_output`, `tool_result`, `role_change`, `end`).

```python
import asyncio
import hoppers as hop

llm = hop.connect_llm("openai", api_key=KEY, model="gpt-4o")

@hop.tool
def move(place: str) -> str:
    """Move to a place: gate, market or tavern."""
    return f"moved to {place}"

guard = hop.Agent("You are a town guard.", llm=llm)

async def main():
    async with hop.App(agents={"guard": guard}, tools=[move]) as app:
        npc = app.session("npc-1", role="guard", instruction="Watches the north gate")
        result = await app.submit(npc, "A stranger approaches")
        print(result.response.content)

asyncio.run(main())
```

## Choosing settings

- `profile="interactive"` (default): one model call per session, lowest latency. Use it for
  games and chat.
- `profile="bulk"`: batches sessions waiting on the same agent. Use it for research and big jobs.
- `batch_size`, `batch_wait`, `concurrency`, `tool_concurrency` override the profile.
- `max_steps` limits model calls per turn (default 5). `tool_timeout` limits one tool call.
- `ready=fn` lets a session wait on its dependencies without holding a slot.
- `memory=hop.Memory(...)` adds long-term memory over a `MemoryStore`.
- A session changes role mid-conversation with the built-in `change_role` tool.
- `hop.CachedChatModel` caches responses for deterministic repeat runs.

## Monitoring

- `hop.App(..., observers=[hop.LoggingObserver(), hop.CostTracker({"model": hop.Price(input=..., output=...)})])`.
  Prices are per million tokens and you supply them. `CostTracker` totals by model, role and session.
- `from hoppers.otel import OTelObserver` gives OpenTelemetry traces and metrics (`pip install "hoppers[otel]"`).
- Write your own by subclassing `hop.Observer` (`on_turn_start`, `on_llm_call`, `on_tool_call`,
  `on_turn_end`, `on_turn_error`). Keep hooks fast.

## Limits and failures

- `hop.App(..., budget=hop.Budget(max_cost=5.0, prices={"model": hop.Price(2.5, 10)}))` stops model
  calls once a token or cost limit is reached (`max_tokens`, `max_session_cost`, ...). Handle `hop.BudgetExceeded`.
- `hop.App(..., circuit_breaker=hop.CircuitBreaker(failure_threshold=5, reset_after=30))` refuses
  calls to a failing model for a while. Handle `hop.CircuitOpen` (it has `.retry_after`).
- Provider retries with backoff and `Retry-After` handling are already built into the HTTP layer.

## Rules that avoid common mistakes

- A session is in one place at a time. Do not run two turns on the same session at once.
- Use one `App` for the whole program and many sessions. Do not create an App per request.
- Keep tool functions fast and side-effect safe. Raise an exception for failure: Hoppers
  reports it to the model as a failed tool result.
- Put stable text (instructions, tool list) first and per-turn text last: Hoppers lays prompts
  out for prefix caching.
- Tests: build agents on a scripted fake model so they need no network or API key.
- Never hard-code API keys. Read them from environment variables.

## Built-in tools

`from hoppers import toolchain`. Each group is a class whose `.tools()` returns normal tools:
`FileTools(root)`, `ShellTools(root, allow_execution=True)` (off by default), `WebTools()`,
`HttpTools(allowed_hosts=...)`, `SearchTools(backend)`, `PdfTools(root)`, `DataTools(root)`,
`CalcTools()`, `ClockTools(now=...)`, `KeyValueStore()`. `toolchain.default_tools(root)` is the
safe set. Paths cannot escape `root`, and network tools refuse private addresses. These are
guard rails, not a sandbox.

`from hoppers.code import CodeKit` is the coding harness: `CodeKit(root, agent=..., plan="auto"|"review", board=TaskBoard(path), shell=True, github="owner/name")`.
`kit.tools()` gives file, search, git, plan, todo and board tools; `kit.instructions()` gives a matching
system prompt. With `plan="review"` file changes are refused until `kit.plan.approve()`. Agents sharing a
`TaskBoard` use `board_claim` / `board_complete`; give each its own `agent` name. GitHub writes and git
commits are opt-in (`github_write=True`, `allow_commit=True`); pushing and merging are never offered.
For long builds: `CodeKit(check=CommandCheck("pytest -q"))` makes `board_complete` refuse until the check passes; `Worktrees(repo)` gives each task its own branch (`create`, `land`); `review_task(llm, task, diff)` reviews a diff; `shell=DockerTools(folder, image=...)` runs commands in a container.

`from hoppers import integrate as ig` connects services. Tools: `ig.SlackTools(allow_send=True, recipients=[...]).tools()` (also Telegram, Email, WhatsApp, Instagram, Discord, Twilio, Drive, Calendar, Notion); sending and writing are off by default. Channels: `ig.Router(app, [ig.TelegramChannel()], allow={"telegram": ["alice"]}).serve(port=8080)` gives each chat its own session. `hoppers add <connector>` saves credentials to `.env`.

Snapshots: `await hop.snapshot(app, sessions=store, extras={"kv": kv})` then `.save("x.hsnap")`; `hop.restore(hop.Snapshot.load(path), app, sessions=store, extras=...)`. `hoppers serve --admin-token T` adds `GET/PUT /v1/snapshot`; CLI `hoppers snapshot|restore` (`--url`/`--token`, or `--session-db/--memory-db/--kv`).

Long sessions: `App(memory_policy=hop.TokenBudget(8000, hop.LLMSummarizer(llm)))` bounds history; `hop.SQLiteSessionStore(path)` and `hoppers serve --session-db` keep sessions outside the process; `hop.SQLiteMemoryStore(path)` is durable long-term memory.

## Serving and deploying

- `hoppers serve module:attr --port 8000` runs an `App` as an HTTP service with
  `POST /v1/sessions/{id}/turns`, `/healthz`, `/readyz` and Prometheus `/metrics`.
  Install with `pip install "hoppers[serve]"`. `module:attr` is an `App` or a function that returns one.
- `hoppers deploy plan|render|up|status|destroy docker|compose|kubernetes module:attr` writes a
  Dockerfile, compose file or manifests and runs `docker` or `kubectl`. Pass secrets with
  `--secret NAME`: values come from the environment and are never written to files.
- Sessions live in the memory of one process unless `hoppers serve --session-db sessions.db` (or
  `create_service(store=hop.SQLiteSessionStore(...))`) is used; then restarts lose nothing and
  replicas sharing the file can serve any session. Without it, route a session id to one replica.
- Long sessions: `memory_policy=hop.TokenBudget(max_tokens, hop.LLMSummarizer(llm))` clips old tool
  results and folds old messages into a summary. `hop.SQLiteMemoryStore(path)` is durable
  long-term memory with a per-session cap.
