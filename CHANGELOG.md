# Changelog

All notable changes to Hoppers are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `hoppers.code`: a coding harness for agents. `CodeKit` wires sandboxed file tools (exact edits, multi-edit, undo, read-before-edit, secret files protected), fast search (`grep` with ripgrep or a Python fallback, `glob`, `outline`, `find_symbol`), git tools (status, diff, log, `apply_patch` with dry run, opt-in branch and commit), GitHub tools over REST (PRs, issues, checks, code search; opt-in writes), a plan-first gate (`PlanTools`, approved by you or a reviewer agent), a todo list, and a `TaskBoard` (SQLite, atomic claims, priorities, dependencies, leases) that several agents share. No extra install needed.

## [0.2.0] - 2026-12-05

### Added
- Reliability: `App(budget=hop.Budget(...))` with token and cost limits per app and per session, and `App(circuit_breaker=hop.CircuitBreaker(...))` that stops calling a failing model connection and probes it again after a delay. Refused turns fail with `BudgetExceeded` or `CircuitOpen`; `hoppers serve` answers 429 and 503 (with `Retry-After`). Provider retries with backoff already existed in the HTTP layer.
- Observability: `App(observers=[...])` with hooks for turn start/end/error, model calls and tool calls. Built in: `LoggingObserver` (plus `JsonFormatter`), `CostTracker` with `Price` per model, and `hoppers.otel.OTelObserver` (traces and metrics, `otel` extra). Observers that raise are logged and skipped. `LLMStep` and `TurnRecord` now carry `output_tokens`. `hoppers serve` gains `--json-logs` and `--log-level`, and more `/metrics`.
- `hoppers install skills`: installs a Hoppers guide for your coding agent (Claude Code, Cursor, Windsurf, Codex, GitHub Copilot, Gemini CLI). Per project or `--global`, `--dry-run`, `--uninstall`. Shared files such as `AGENTS.md` only get a managed block; your own content is never touched.
- `hoppers.deploy`: `Docker`, `Compose` and `Kubernetes` targets with `plan()`, `render()`, `deploy()`, `status()` and `destroy()`, and a `hoppers deploy` command. Scale with `replicas`; remote zmq workers are not part of this release. They shell out to `docker` and `kubectl`; secrets are read from the environment and never written to files.
- `hoppers serve module:attr`: runs an App as an HTTP service (`POST /v1/sessions/{id}/turns` with JSON or SSE answers and `Idempotency-Key` replay, `/healthz`, `/readyz`, Prometheus `/metrics`, session limit, graceful drain on shutdown). Needs the new `serve` extra (Starlette and uvicorn).
- MIT license.
- `hoppers.__version__`, read from the installed package metadata.
- GitHub Actions: CI (tests and a wheel install check on Python 3.12 and 3.13) and a release workflow that publishes to PyPI with Trusted Publishing.

## [0.1.1]

- First public release on PyPI.
