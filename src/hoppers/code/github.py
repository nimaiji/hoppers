"""GitHub tools over the REST API: repos, branches, pull requests, issues, checks."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from hoppers.toolchain._common import truncate
from hoppers.tools import Tool

_NAME = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class GitHubTools:
    """Work with one GitHub repository.

    Reads are always on.  Writes (``gh_create_pr``, ``gh_create_issue``,
    ``gh_comment``) need ``allow_write=True``.  Merging, closing, force
    pushing and deleting are never offered.  Only ``api.github.com`` (or the
    ``api_url`` you give for Enterprise) is ever contacted.

    Parameters
    ----------
    repo:
        ``"owner/name"``.  If omitted it is read from the ``origin`` remote
        of ``root``.
    token:
        A token.  Falls back to ``GITHUB_TOKEN``, ``GH_TOKEN`` and then
        ``gh auth token`` if the GitHub CLI is installed.  Public repos work
        without one, at a low rate limit.  Use a fine-grained token scoped
        to this repository.
    allow_write:
        Add the write tools.
    transport:
        An ``httpx`` transport, for tests.
    """

    def __init__(
        self,
        repo: str | None = None,
        *,
        root: str | Path = ".",
        token: str | None = None,
        allow_write: bool = False,
        api_url: str = "https://api.github.com",
        transport: httpx.AsyncBaseTransport | None = None,
        max_output: int = 20_000,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.repo = repo or _repo_from_remote(self.root)
        if self.repo is not None and not _NAME.match(self.repo):
            raise ValueError(f"repo must look like 'owner/name', got {self.repo!r}")
        self._token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or _gh_token()
        self.allow_write = allow_write
        self.api_url = api_url.rstrip("/")
        self._transport = transport
        self.max_output = max_output

    async def _api(self, method: str, path: str, *, params: dict | None = None, body: dict | None = None, accept: str = "application/vnd.github+json") -> Any:
        headers = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "hoppers-code"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        async with httpx.AsyncClient(timeout=30, transport=self._transport) as c:
            r = await c.request(method, f"{self.api_url}{path}", params=params, json=body, headers=headers)
        if r.status_code >= 400:
            try:
                msg = r.json().get("message", r.text)
            except ValueError:
                msg = r.text
            hint = " (set GITHUB_TOKEN or sign in with `gh auth login`)" if r.status_code in (401, 403, 404) and not self._token else ""
            raise RuntimeError(f"GitHub {r.status_code}: {msg[:300]}{hint}")
        if accept.endswith("diff"):
            return r.text
        return r.json() if r.content else None

    def _r(self) -> str:
        if not self.repo:
            raise ValueError("no repository: pass repo='owner/name' (no GitHub origin remote found)")
        return f"/repos/{self.repo}"

    # -- read -----------------------------------------------------------

    async def gh_repo_info(self) -> str:
        """Show the repository: description, default branch, visibility, open issue count."""
        d = await self._api("GET", self._r())
        return (
            f"{d['full_name']}  default branch: {d['default_branch']}  "
            f"{'private' if d.get('private') else 'public'}  open issues+PRs: {d['open_issues_count']}\n{d.get('description') or ''}"
        )

    async def gh_list_branches(self, max_results: int = 30) -> str:
        """List branches of the repository."""
        d = await self._api("GET", f"{self._r()}/branches", params={"per_page": min(max_results, 100)})
        return "\n".join(b["name"] + (" (protected)" if b.get("protected") else "") for b in d) or "no branches"

    async def gh_list_prs(self, state: str = "open", max_results: int = 20) -> str:
        """List pull requests. state is open, closed or all."""
        d = await self._api("GET", f"{self._r()}/pulls", params={"state": _state(state), "per_page": min(max_results, 100)})
        return "\n".join(f"#{p['number']} [{p['state']}{' draft' if p.get('draft') else ''}] {p['title']}  ({p['head']['ref']} -> {p['base']['ref']}) by {p['user']['login']}" for p in d) or "no pull requests"

    async def gh_get_pr(self, number: int, include_diff: bool = False) -> str:
        """Show a pull request: description, branches, change size, and optionally its full diff."""
        p = await self._api("GET", f"{self._r()}/pulls/{int(number)}")
        out = (
            f"#{p['number']} {p['title']}  [{p['state']}{', merged' if p.get('merged') else ''}]\n"
            f"{p['head']['ref']} -> {p['base']['ref']}  +{p['additions']} -{p['deletions']} in {p['changed_files']} files\n\n{p.get('body') or ''}"
        )
        if include_diff:
            diff = await self._api("GET", f"{self._r()}/pulls/{int(number)}", accept="application/vnd.github.diff")
            out += "\n\n" + truncate(diff, self.max_output, note="diff")
        return out

    async def gh_pr_checks(self, number: int) -> str:
        """Show CI check results for a pull request's latest commit."""
        p = await self._api("GET", f"{self._r()}/pulls/{int(number)}")
        d = await self._api("GET", f"{self._r()}/commits/{p['head']['sha']}/check-runs", params={"per_page": 100})
        runs = d.get("check_runs", [])
        return "\n".join(f"{c['name']}: {c['conclusion'] or c['status']}" for c in runs) or "no checks reported"

    async def gh_pr_comments(self, number: int) -> str:
        """Show review comments (on code) and discussion comments on a pull request."""
        rev = await self._api("GET", f"{self._r()}/pulls/{int(number)}/comments", params={"per_page": 100})
        con = await self._api("GET", f"{self._r()}/issues/{int(number)}/comments", params={"per_page": 100})
        lines = [f"[{c['path']}:{c.get('line') or c.get('original_line')}] {c['user']['login']}: {c['body']}" for c in rev]
        lines += [f"{c['user']['login']}: {c['body']}" for c in con]
        return truncate("\n---\n".join(lines) or "no comments", self.max_output)

    async def gh_list_issues(self, state: str = "open", labels: str = "", max_results: int = 20) -> str:
        """List issues (pull requests excluded). labels is a comma-separated filter."""
        params: dict[str, Any] = {"state": _state(state), "per_page": min(max_results, 100)}
        if labels:
            params["labels"] = labels
        d = await self._api("GET", f"{self._r()}/issues", params=params)
        return "\n".join(f"#{i['number']} [{i['state']}] {i['title']}  {','.join(l['name'] for l in i['labels'])}" for i in d if "pull_request" not in i) or "no issues"

    async def gh_get_issue(self, number: int) -> str:
        """Show an issue with its description and comments."""
        i = await self._api("GET", f"{self._r()}/issues/{int(number)}")
        cs = await self._api("GET", f"{self._r()}/issues/{int(number)}/comments", params={"per_page": 50})
        out = f"#{i['number']} {i['title']} [{i['state']}] by {i['user']['login']}\n\n{i.get('body') or ''}"
        for c in cs:
            out += f"\n---\n{c['user']['login']}: {c['body']}"
        return truncate(out, self.max_output)

    async def gh_search_code(self, query: str, max_results: int = 15) -> str:
        """Search code in this repository on GitHub (default branch only)."""
        d = await self._api("GET", "/search/code", params={"q": f"{query} repo:{self.repo}", "per_page": min(max_results, 50)})
        return "\n".join(f"{i['path']}" for i in d.get("items", [])) or "no matches"

    # -- write ----------------------------------------------------------

    async def gh_create_pr(self, title: str, body: str, head: str, base: str = "", draft: bool = True) -> str:
        """Open a pull request from a branch that is already pushed. Opens as a draft unless draft is false. Base defaults to the repository's default branch."""
        if not base:
            base = (await self._api("GET", self._r()))["default_branch"]
        p = await self._api("POST", f"{self._r()}/pulls", body={"title": title, "body": body, "head": head, "base": base, "draft": draft})
        return f"Opened #{p['number']}: {p['html_url']}"

    async def gh_create_issue(self, title: str, body: str = "", labels: list[str] | None = None) -> str:
        """Open an issue."""
        i = await self._api("POST", f"{self._r()}/issues", body={"title": title, "body": body, "labels": labels or []})
        return f"Opened #{i['number']}: {i['html_url']}"

    async def gh_comment(self, number: int, body: str) -> str:
        """Comment on an issue or pull request."""
        c = await self._api("POST", f"{self._r()}/issues/{int(number)}/comments", body={"body": body})
        return f"Commented: {c['html_url']}"

    # -- registry -------------------------------------------------------

    def tools(self) -> list[Tool]:
        fns: list[Any] = [
            self.gh_repo_info, self.gh_list_branches, self.gh_list_prs, self.gh_get_pr, self.gh_pr_checks,
            self.gh_pr_comments, self.gh_list_issues, self.gh_get_issue, self.gh_search_code,
        ]
        if self.allow_write:
            fns += [self.gh_create_pr, self.gh_create_issue, self.gh_comment]
        return [Tool(f, name=f.__name__) for f in fns]


def _state(s: str) -> str:
    if s not in ("open", "closed", "all"):
        raise ValueError("state must be open, closed or all")
    return s


def _repo_from_remote(root: Path) -> str | None:
    git = shutil.which("git")
    if not git:
        return None
    try:
        url = subprocess.run([git, "remote", "get-url", "origin"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", url)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _gh_token() -> str | None:
    gh = shutil.which("gh")
    if not gh:
        return None
    try:
        out = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None
