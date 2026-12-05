"""Git tools: status, diff, log, apply a patch, and (opt-in) branch and commit."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool

_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@{}^~-]*$")


class GitTools:
    """Inspect and change a git working tree.

    Read tools (``git_status``, ``git_diff``, ``git_log``, ``git_show``) are
    always on.  ``apply_patch`` changes files, so it follows ``read_only`` and
    the ``gate``.  ``git_branch`` and ``git_commit`` need ``allow_commit``.
    Pushing is never offered: the agent hands work back through a branch or
    a pull request.

    Parameters
    ----------
    root:
        Folder inside the repository.
    gate:
        Same as :class:`CodeTools`: return a reason string to refuse changes.
    allow_commit:
        Add ``git_branch`` and ``git_commit``.  Commits never skip hooks and
        never carry a co-author trailer unless you add one yourself.
    protected_branches:
        Branches ``git_commit`` refuses to commit on.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        read_only: bool = False,
        gate: Callable[[], str | None] | None = None,
        allow_commit: bool = False,
        protected_branches: tuple[str, ...] = ("main", "master"),
        max_output: int = 30_000,
    ) -> None:
        self.box = Sandbox(root, read_only=read_only)
        self.gate = gate
        self.allow_commit = allow_commit and not read_only
        self.protected_branches = protected_branches
        self.max_output = max_output

    async def _git(self, *args: str, stdin: str | None = None, check: bool = True) -> str:
        git = shutil.which("git")
        if not git:
            raise RuntimeError("git is not installed")
        proc = await asyncio.create_subprocess_exec(
            git, *args,
            cwd=self.box.root,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "LC_ALL": "C"},
        )
        out, _ = await asyncio.wait_for(proc.communicate(stdin.encode() if stdin is not None else None), 60)
        text = out.decode("utf-8", errors="replace")
        if check and proc.returncode != 0:
            raise RuntimeError(text.strip() or f"git {args[0]} failed")
        return text

    def _changes_allowed(self) -> None:
        if self.box.read_only:
            raise PermissionError("the git tools are read-only")
        if self.gate is not None and (reason := self.gate()):
            raise PermissionError(reason)

    @staticmethod
    def _ref(ref: str) -> str:
        if not _REF.match(ref) or ref.startswith("-") or ".." in ref.replace("...", ""):
            raise ValueError(f"unusable ref {ref!r}")
        return ref

    # -- read -----------------------------------------------------------

    async def git_status(self) -> str:
        """Show the current branch and which files are modified, added, deleted or untracked."""
        out = await self._git("status", "--short", "--branch")
        return out.strip() or "clean"

    async def git_diff(self, path: str = "", staged: bool = False, base: str = "", stat_only: bool = False) -> str:
        """Show changes as a unified diff. Set staged for what is staged, base for a comparison like 'main' (shows what this branch changed), stat_only for a file summary. path limits to one file or folder."""
        args = ["diff", "--no-color"]
        if staged:
            args.append("--cached")
        if stat_only:
            args.append("--stat")
        if base:
            args.append(f"{self._ref(base)}...HEAD")
        if path:
            args += ["--", str(self.box.resolve(path).relative_to(self.box.root))]
        out = await self._git(*args)
        return truncate(out, self.max_output, note="diff") if out.strip() else "no changes"

    async def git_log(self, max_count: int = 15, path: str = "") -> str:
        """Show recent commits (hash, date, author, subject), optionally for one path."""
        args = ["log", f"--max-count={min(max(max_count, 1), 100)}", "--date=short", "--format=%h %ad %an  %s"]
        if path:
            args += ["--", str(self.box.resolve(path).relative_to(self.box.root))]
        return (await self._git(*args)).strip() or "no commits"

    async def git_show(self, ref: str = "HEAD", stat_only: bool = True) -> str:
        """Show one commit's message and changes."""
        args = ["show", "--no-color", self._ref(ref)]
        if stat_only:
            args.append("--stat")
        return truncate(await self._git(*args), self.max_output, note="output")

    # -- change ---------------------------------------------------------

    async def apply_patch(self, patch: str, check_only: bool = False) -> str:
        """Apply a unified diff (git format, paths relative to the project root). Use check_only first to test it. Fails without changing anything if any hunk does not fit."""
        self._changes_allowed()
        if not patch.endswith("\n"):
            patch += "\n"
        for m in re.finditer(r"^(?:\+\+\+|---) (?:[ab]/)?(\S+)", patch, re.M):
            name = m.group(1)
            if name != "/dev/null":
                self.box.resolve(name, write=True)
                if ".git" in Path(name).parts:
                    raise PermissionError("patches may not touch .git")
        fd, tmp = tempfile.mkstemp(suffix=".patch")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(patch)
            await self._git("apply", "--check", "--whitespace=nowarn", tmp)
            if check_only:
                return "patch applies cleanly"
            await self._git("apply", "--whitespace=nowarn", tmp)
        finally:
            os.unlink(tmp)
        return "patch applied\n" + await self._git("diff", "--stat", "--no-color")

    async def git_branch(self, name: str, base: str = "") -> str:
        """Create a new branch and switch to it, optionally from a base ref."""
        self._changes_allowed()
        self._ref(name)
        args = ["switch", "-c", name] + ([self._ref(base)] if base else [])
        await self._git(*args)
        return f"on new branch {name}"

    async def git_commit(self, message: str, paths: list[str] | None = None) -> str:
        """Stage the given paths (or all changes if none) and commit. Refuses on protected branches such as main."""
        self._changes_allowed()
        branch = (await self._git("rev-parse", "--abbrev-ref", "HEAD", check=False)).strip()
        if branch in self.protected_branches:
            raise PermissionError(f"refusing to commit on protected branch {branch!r}; use git_branch first")
        if not message.strip():
            raise ValueError("commit message is empty")
        if paths:
            rels = [str(self.box.resolve(p).relative_to(self.box.root)) for p in paths]
            await self._git("add", "--", *rels)
        else:
            await self._git("add", "-A")
        out = await self._git("commit", "-m", message)
        return out.strip().splitlines()[0] if out.strip() else "committed"

    # -- registry -------------------------------------------------------

    def tools(self) -> list[Tool]:
        fns: list[Any] = [self.git_status, self.git_diff, self.git_log, self.git_show]
        if not self.box.read_only:
            fns.append(self.apply_patch)
        if self.allow_commit:
            fns += [self.git_branch, self.git_commit]
        return [Tool(f, name=f.__name__) for f in fns]
