"""File tools, confined to a working-directory root."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool


class FileTools:
    """Read, write, edit, list, find and search files under one root.

    Parameters
    ----------
    root:
        Working directory.  Nothing outside it is reachable.
    read_only:
        Leave out the tools that change files.
    allow_delete:
        Add ``delete_file`` (off by default).
    max_read_chars:
        Cap on what one ``read_file`` returns.
    max_write_bytes:
        Cap on one write.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        read_only: bool = False,
        allow_delete: bool = False,
        max_read_chars: int = 20_000,
        max_write_bytes: int = 5_000_000,
    ) -> None:
        self.box = Sandbox(root, read_only=read_only)
        self.allow_delete = allow_delete and not read_only
        self.max_read_chars = max_read_chars
        self.max_write_bytes = max_write_bytes

    @property
    def root(self) -> Path:
        return self.box.root

    # -- tools ----------------------------------------------------------

    async def read_file(self, path: str, start_line: int = 1, max_lines: int = 400) -> str:
        """Read a text file. Lines are numbered; use start_line and max_lines to page through large files."""
        p = self.box.resolve(path)

        def work() -> str:
            if not p.is_file():
                raise FileNotFoundError(f"no such file: {path}")
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(start_line, 1)
            chunk = lines[start - 1 : start - 1 + max(max_lines, 1)]
            body = "\n".join(f"{start + i:>5}  {ln}" for i, ln in enumerate(chunk))
            end = start + len(chunk) - 1
            tail = f"\n[showing lines {start}-{end} of {len(lines)}]" if end < len(lines) or start > 1 else ""
            return truncate(body, self.max_read_chars, note="file content") + tail

        return await asyncio.to_thread(work)

    async def write_file(self, path: str, content: str, append: bool = False) -> str:
        """Write text to a file, creating parent folders. Set append to add to the end instead of replacing."""
        p = self.box.resolve(path, write=True)
        data = content.encode("utf-8")
        if len(data) > self.max_write_bytes:
            raise ValueError(f"content is {len(data)} bytes, limit is {self.max_write_bytes}")

        def work() -> str:
            p.parent.mkdir(parents=True, exist_ok=True)
            if append:
                with p.open("ab") as f:
                    f.write(data)
            else:
                fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".hop-")
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp, p)
            return f"{'Appended' if append else 'Wrote'} {len(data)} bytes to {self.box.rel(p)}"

        return await asyncio.to_thread(work)

    async def edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Replace text in a file. `old` must match exactly once unless replace_all is set."""
        p = self.box.resolve(path, write=True)

        def work() -> str:
            text = p.read_text(encoding="utf-8")
            n = text.count(old)
            if not old:
                raise ValueError("old text is empty")
            if n == 0:
                raise ValueError("old text not found")
            if n > 1 and not replace_all:
                raise ValueError(f"old text appears {n} times; add context or set replace_all")
            p.write_text(text.replace(old, new), encoding="utf-8")
            return f"Replaced {n} occurrence(s) in {self.box.rel(p)}"

        return await asyncio.to_thread(work)

    async def list_dir(self, path: str = ".", recursive: bool = False, max_entries: int = 200) -> str:
        """List a folder. Folders end in '/'. Set recursive to walk subfolders."""
        p = self.box.resolve(path)

        def work() -> str:
            if not p.is_dir():
                raise NotADirectoryError(f"not a folder: {path}")
            out: list[str] = []
            it = p.rglob("*") if recursive else p.iterdir()
            for e in sorted(it):
                if any(part.startswith(".") for part in e.relative_to(p).parts):
                    continue
                out.append(self.box.rel(e) + ("/" if e.is_dir() else ""))
                if len(out) >= max_entries:
                    out.append(f"[... stopped at {max_entries} entries]")
                    break
            return "\n".join(out) or "(empty)"

        return await asyncio.to_thread(work)

    async def find_files(self, pattern: str, path: str = ".", max_results: int = 100) -> str:
        """Find files by glob pattern (like '*.py' or 'docs/**/*.md')."""
        p = self.box.resolve(path)

        def work() -> str:
            hits = [
                self.box.rel(e)
                for e in sorted(p.rglob(pattern) if "/" in pattern or "**" in pattern else p.rglob("*"))
                if e.is_file()
                and ("/" in pattern or "**" in pattern or fnmatch.fnmatch(e.name, pattern))
            ]
            more = len(hits) - max_results
            hits = hits[:max_results]
            if more > 0:
                hits.append(f"[... {more} more]")
            return "\n".join(hits) or "no matches"

        return await asyncio.to_thread(work)

    async def grep(
        self, pattern: str, path: str = ".", glob: str = "*", max_matches: int = 100
    ) -> str:
        """Search file contents with a regular expression. Returns 'file:line: text' lines."""
        p = self.box.resolve(path)
        rx = re.compile(pattern)

        def work() -> str:
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            out: list[str] = []
            for f in files:
                if not fnmatch.fnmatch(f.name, glob) or any(
                    s.startswith(".") for s in f.relative_to(self.box.root).parts
                ):
                    continue
                try:
                    with f.open(encoding="utf-8") as fh:
                        for i, line in enumerate(fh, 1):
                            if rx.search(line):
                                out.append(f"{self.box.rel(f)}:{i}: {line.rstrip()[:300]}")
                                if len(out) >= max_matches:
                                    return "\n".join(out) + f"\n[... stopped at {max_matches} matches]"
                except (UnicodeDecodeError, OSError):
                    continue
            return "\n".join(out) or "no matches"

        return await asyncio.to_thread(work)

    async def delete_file(self, path: str) -> str:
        """Delete one file (not a folder)."""
        p = self.box.resolve(path, write=True)
        if not p.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        await asyncio.to_thread(p.unlink)
        return f"Deleted {self.box.rel(p)}"

    # -- registry -------------------------------------------------------

    def tools(self) -> list[Tool]:
        fns: list[Any] = [self.read_file, self.list_dir, self.find_files, self.grep]
        if not self.box.read_only:
            fns += [self.write_file, self.edit_file]
        if self.allow_delete:
            fns.append(self.delete_file)
        return [Tool(f, name=f.__name__) for f in fns]
