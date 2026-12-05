"""Read, search, edit and undo: the file side of the coding harness."""

from __future__ import annotations

import ast
import asyncio
import difflib
import fnmatch
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool

#: Folders never searched or listed.
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "dist", "build", ".tox"}

#: File names and patterns agents may not read or write (secrets).
DENY_PATTERNS = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "credentials*.json", ".netrc", ".npmrc", ".pypirc")


class CodeTools:
    """Code-aware file tools confined to one project root.

    Differences from ``toolchain.FileTools``: numbered reads with a
    read-before-edit rule, ``edit_file`` that must match exactly once,
    ``multi_edit`` that applies a batch atomically, a fast ``grep`` (uses
    ripgrep when installed), ``glob``, ``outline`` and ``undo``.

    Parameters
    ----------
    root:
        Project root.  Nothing outside it is reachable.
    read_only:
        Leave out every tool that changes files.
    gate:
        Called before every change.  Return ``None`` to allow it, or a
        string (the reason) to refuse.  ``PlanTools.gate`` plugs in here to
        require an approved plan.
    require_read:
        An existing file must be read in this session before it can be
        edited or overwritten, and must not have changed since.
    deny:
        File-name patterns that are off limits (default: secrets).
    max_read_chars:
        Cap on what one ``read_file`` returns.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        read_only: bool = False,
        gate: Callable[[], str | None] | None = None,
        require_read: bool = True,
        deny: tuple[str, ...] = DENY_PATTERNS,
        max_read_chars: int = 30_000,
        max_write_bytes: int = 2_000_000,
    ) -> None:
        self.box = Sandbox(root, read_only=read_only)
        self.gate = gate
        self.require_read = require_read
        self.deny = deny
        self.max_read_chars = max_read_chars
        self.max_write_bytes = max_write_bytes
        self._seen: dict[Path, float] = {}  # path -> mtime when last read or written by us
        self._undo: list[tuple[Path, bytes | None]] = []  # None = file did not exist

    @property
    def root(self) -> Path:
        return self.box.root

    # -- helpers --------------------------------------------------------

    def _path(self, path: str, *, write: bool = False) -> Path:
        p = self.box.resolve(path, write=write)
        rel = p.relative_to(self.box.root) if p != self.box.root else Path(".")
        if ".git" in rel.parts:
            raise PermissionError("the .git folder is off limits; use the git tools")
        if any(fnmatch.fnmatch(p.name, pat) for pat in self.deny):
            raise PermissionError(f"{rel} matches a protected file pattern (secrets)")
        if write and self.gate is not None:
            reason = self.gate()
            if reason:
                raise PermissionError(reason)
        return p

    def _check_fresh(self, p: Path) -> None:
        if not self.require_read or not p.exists():
            return
        seen = self._seen.get(p)
        if seen is None:
            raise PermissionError(f"read {self.box.rel(p)} with read_file before changing it")
        if p.stat().st_mtime != seen:
            raise PermissionError(f"{self.box.rel(p)} changed since you read it; read it again")

    def _save(self, p: Path, text: str) -> None:
        data = text.encode("utf-8")
        if len(data) > self.max_write_bytes:
            raise ValueError(f"content is {len(data)} bytes, limit is {self.max_write_bytes}")
        self._undo.append((p, p.read_bytes() if p.exists() else None))
        del self._undo[:-50]
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".hop-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if p.exists():
            shutil.copymode(p, tmp)
        os.replace(tmp, p)
        self._seen[p] = p.stat().st_mtime

    def _iter_files(self, base: Path):
        if base.is_file():
            yield base
            return
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                if any(fnmatch.fnmatch(name, pat) for pat in self.deny):
                    continue
                yield Path(dirpath) / name

    # -- read tools -----------------------------------------------------

    async def read_file(self, path: str, start_line: int = 1, max_lines: int = 500) -> str:
        """Read a text file with line numbers. Page through big files with start_line and max_lines."""
        p = self._path(path)

        def work() -> str:
            if not p.is_file():
                raise FileNotFoundError(f"no such file: {path}")
            raw = p.read_bytes()
            if b"\0" in raw[:8000]:
                raise ValueError(f"{path} looks binary")
            lines = raw.decode("utf-8", errors="replace").splitlines()
            self._seen[p] = p.stat().st_mtime
            start = max(start_line, 1)
            chunk = lines[start - 1 : start - 1 + max(max_lines, 1)]
            body = "\n".join(f"{start + i:>5}\t{ln}" for i, ln in enumerate(chunk))
            end = start + len(chunk) - 1
            tail = f"\n[lines {start}-{end} of {len(lines)}]" if end < len(lines) or start > 1 else ""
            return truncate(body, self.max_read_chars, note="file content") + tail

        return await asyncio.to_thread(work)

    async def glob(self, pattern: str, path: str = ".", max_results: int = 200) -> str:
        """Find files by glob (like 'src/**/*.py' or '*.md'). Skips .git, node_modules and similar."""
        base = self._path(path)

        def work() -> str:
            deep = "/" in pattern or "**" in pattern
            rx = _glob_rx(pattern)
            hits = []
            for f in self._iter_files(base):
                rel = self.box.rel(f)
                if (deep and rx.match(rel)) or (not deep and fnmatch.fnmatch(f.name, pattern)):
                    hits.append(rel)
            more = len(hits) - max_results
            out = hits[:max_results]
            if more > 0:
                out.append(f"[... {more} more]")
            return "\n".join(out) or "no matches"

        return await asyncio.to_thread(work)

    async def grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str = "",
        context: int = 0,
        ignore_case: bool = False,
        max_matches: int = 100,
    ) -> str:
        """Search file contents with a regular expression. Returns 'file:line: text'. Use glob to limit files (like '*.py') and context for surrounding lines."""
        base = self._path(path)
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "--line-number", "--no-heading", "--color=never", "--max-columns=300", "-e", pattern]
            if ignore_case:
                cmd.append("-i")
            if context > 0:
                cmd += ["-C", str(min(context, 10))]
            if glob:
                cmd += ["-g", glob]
            for pat in self.deny:
                cmd += ["-g", f"!{pat}"]
            for d in sorted(SKIP_DIRS):
                cmd += ["-g", f"!{d}"]
            cmd += ["--", str(base)]

            def run_rg() -> str:
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=self.box.root, timeout=30)
                if proc.returncode == 2 and not proc.stdout:
                    raise ValueError(proc.stderr.strip() or "bad pattern")
                lines = proc.stdout.splitlines()[: max_matches * (1 + 2 * min(context, 10))]
                prefix = str(self.box.root) + os.sep
                lines = [ln.removeprefix(prefix) if ln.startswith(prefix) else ln for ln in lines]
                return "\n".join(lines)

            out = await asyncio.to_thread(run_rg)
            return out or "no matches"

        rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)

        def work() -> str:
            out: list[str] = []
            count = 0
            for f in self._iter_files(base):
                if glob and not fnmatch.fnmatch(f.name, glob):
                    continue
                try:
                    lines = f.read_text(encoding="utf-8").splitlines()
                except (UnicodeDecodeError, OSError):
                    continue
                rel = self.box.rel(f)
                for i, line in enumerate(lines):
                    if rx.search(line):
                        lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                        for j in range(lo, hi):
                            sep = ":" if j == i else "-"
                            out.append(f"{rel}{sep}{j + 1}{sep} {lines[j][:300]}")
                        count += 1
                        if count >= max_matches:
                            return "\n".join(out) + f"\n[... stopped at {max_matches} matches]"
            return "\n".join(out) or "no matches"

        return await asyncio.to_thread(work)

    async def outline(self, path: str) -> str:
        """List the classes, functions and methods in a file with line numbers. Works best for Python; other languages use a pattern match."""
        p = self._path(path)

        def work() -> str:
            if p.is_dir():
                parts = []
                for f in self._iter_files(p):
                    if f.suffix in _OUTLINE_SUFFIXES:
                        o = _outline_text(f)
                        if o:
                            parts.append(f"{self.box.rel(f)}\n{o}")
                    if len(parts) >= 60:
                        parts.append("[... more files]")
                        break
                return truncate("\n\n".join(parts) or "no symbols found", self.max_read_chars)
            if not p.is_file():
                raise FileNotFoundError(f"no such file: {path}")
            return _outline_text(p) or "no symbols found"

        return await asyncio.to_thread(work)

    async def find_symbol(self, name: str, path: str = ".") -> str:
        """Find where a class, function or constant is defined (not just used)."""
        base = self._path(path)
        rx = re.compile(
            rf"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|func|fn|struct|interface|type|enum|const|let|var|pub\s+fn)\s+{re.escape(name)}\b"
            rf"|^\s*{re.escape(name)}\s*[:=]"
        )

        def work() -> str:
            out = []
            for f in self._iter_files(base):
                if f.suffix not in _OUTLINE_SUFFIXES and f.suffix not in {".c", ".h", ".cpp", ".rb", ".php"}:
                    continue
                try:
                    for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                        if rx.search(line):
                            out.append(f"{self.box.rel(f)}:{i}: {line.strip()[:200]}")
                except (UnicodeDecodeError, OSError):
                    continue
                if len(out) >= 50:
                    break
            return "\n".join(out) or "no definition found"

        return await asyncio.to_thread(work)

    async def project_map(self, max_chars: int = 6000, path: str = ".") -> str:
        """A compact map of the project: every source file with its classes and functions, and which files import which. Use it first on an unfamiliar codebase, then read_file only what you need."""
        base = self._path(path)

        def work() -> str:
            files = [f for f in self._iter_files(base) if f.suffix in _OUTLINE_SUFFIXES]
            if not files:
                return "no source files yet"
            mods = {self.box.rel(f)[:-3].replace(os.sep, "."): self.box.rel(f) for f in files if f.suffix == ".py"}
            lines = [f"{len(files)} source files"]
            # tests last, so a long map keeps the real code
            files.sort(key=lambda f: (_is_test(f), self.box.rel(f)))
            for f in files:
                rel = self.box.rel(f)
                symbols = [ln.strip() for ln in _outline_text(f).splitlines()]
                names = [re.sub(r"^\d+\s+", "", x) for x in symbols if not x.split(None, 1)[-1].startswith(("def _", "async def _"))]
                lines.append(f"{rel}" + (f"  (imports: {', '.join(_py_imports(f, mods))})" if f.suffix == ".py" and _py_imports(f, mods) else ""))
                lines += [f"    {n}" for n in names[:25]]
                if len(names) > 25:
                    lines.append(f"    [... {len(names) - 25} more]")
            return truncate("\n".join(lines), max_chars, note="map")

        return await asyncio.to_thread(work)

    # -- change tools ---------------------------------------------------

    async def write_file(self, path: str, content: str) -> str:
        """Create a file or replace it completely. An existing file must be read first. Prefer edit_file for small changes."""
        p = self._path(path, write=True)

        def work() -> str:
            self._check_fresh(p)
            old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
            self._save(p, content)
            if old is None:
                return f"Created {self.box.rel(p)} ({len(content.splitlines())} lines)"
            return f"Overwrote {self.box.rel(p)}\n" + _short_diff(old, content, self.box.rel(p))

        return await asyncio.to_thread(work)

    async def edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Replace exact text in a file. `old` must match exactly once (include surrounding lines to make it unique) unless replace_all is set. The file must be read first."""
        return await self.multi_edit(path, [{"old": old, "new": new, "replace_all": replace_all}])

    async def multi_edit(self, path: str, edits: list[dict[str, Any]]) -> str:
        """Apply several edits to one file in order, all or nothing. Each edit is {"old": ..., "new": ..., "replace_all": false}."""
        p = self._path(path, write=True)

        def work() -> str:
            if not p.is_file():
                raise FileNotFoundError(f"no such file: {path}")
            self._check_fresh(p)
            before = p.read_text(encoding="utf-8")
            text = before
            for i, e in enumerate(edits, 1):
                old, new = e.get("old", ""), e.get("new", "")
                if not old:
                    raise ValueError(f"edit {i}: old text is empty")
                n = text.count(old)
                if n == 0:
                    raise ValueError(f"edit {i}: old text not found" + _near_miss(text, old))
                if n > 1 and not e.get("replace_all"):
                    raise ValueError(f"edit {i}: old text appears {n} times; add context or set replace_all")
                text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
            self._save(p, text)
            return f"Applied {len(edits)} edit(s) to {self.box.rel(p)}\n" + _short_diff(before, text, self.box.rel(p))

        return await asyncio.to_thread(work)

    async def undo(self) -> str:
        """Undo the last file change made through these tools (up to 50 steps back)."""
        if self.box.read_only:
            raise PermissionError("the code tools are read-only")
        if self.gate is not None and (reason := self.gate()):
            raise PermissionError(reason)

        def work() -> str:
            if not self._undo:
                return "nothing to undo"
            p, data = self._undo.pop()
            if data is None:
                p.unlink(missing_ok=True)
                self._seen.pop(p, None)
                return f"Removed {self.box.rel(p)} (it was created by an earlier step)"
            p.write_bytes(data)
            self._seen[p] = p.stat().st_mtime
            return f"Restored {self.box.rel(p)}"

        return await asyncio.to_thread(work)

    # -- registry -------------------------------------------------------

    def tools(self) -> list[Tool]:
        fns: list[Any] = [self.read_file, self.glob, self.grep, self.outline, self.find_symbol, self.project_map]
        if not self.box.read_only:
            fns += [self.edit_file, self.multi_edit, self.write_file, self.undo]
        return [Tool(f, name=f.__name__) for f in fns]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_OUTLINE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".swift", ".rb", ".php", ".c", ".h", ".cpp", ".cs"}

_GENERIC = re.compile(
    r"^(\s*)(?:export\s+(?:default\s+)?)?(?:pub(?:\([a-z]+\))?\s+)?(?:public\s+|private\s+|protected\s+|static\s+|final\s+|abstract\s+)*"
    r"(?:async\s+)?(class|interface|struct|enum|trait|impl|func|fn|function|def|type)\s+([A-Za-z_][\w$]*)"
)


def _outline_text(p: Path) -> str:
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return ""
    if p.suffix == ".py":
        try:
            return _py_outline(ast.parse(text))
        except SyntaxError:
            pass
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        m = _GENERIC.match(line)
        if m:
            out.append(f"{i:>5}  {m.group(1)}{m.group(2)} {m.group(3)}")
    return "\n".join(out)


def _py_outline(tree: ast.AST) -> str:
    out: list[str] = []

    def visit(node: ast.AST, depth: int) -> None:
        for child in getattr(node, "body", []):
            if isinstance(child, ast.ClassDef):
                out.append(f"{child.lineno:>5}  {'  ' * depth}class {child.name}")
                visit(child, depth + 1)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kw = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                out.append(f"{child.lineno:>5}  {'  ' * depth}{kw} {child.name}({_args(child)})")
            elif depth == 0 and isinstance(child, ast.Assign):
                for t in child.targets:
                    if isinstance(t, ast.Name) and t.id.isupper():
                        out.append(f"{child.lineno:>5}  {t.id}")

    visit(tree, 0)
    return "\n".join(out)


def _args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
    return ", ".join(n for n in names if n not in ("self", "cls"))


def _glob_rx(pattern: str) -> re.Pattern[str]:
    """Glob to regex: ``**`` crosses folders, ``*`` and ``?`` do not."""
    out, i = "", 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
            continue
        if pattern.startswith("**", i):
            out += ".*"
            i += 2
            continue
        out += "[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c)
        i += 1
    return re.compile(out + r"\Z")


def _short_diff(old: str, new: str, name: str, limit: int = 40) -> str:
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"a/{name}", f"b/{name}", lineterm="", n=1))
    if len(diff) > limit:
        diff = diff[:limit] + [f"[... diff truncated, {len(diff) - limit} more lines]"]
    return "\n".join(diff)


def _near_miss(text: str, old: str) -> str:
    first = old.strip().splitlines()[0].strip() if old.strip() else ""
    if not first:
        return ""
    for i, line in enumerate(text.splitlines(), 1):
        if first in line:
            return f" (the first line of it does appear at line {i}; check whitespace and the following lines)"
    return ""


def _is_test(f: Path) -> bool:
    return f.name.startswith("test_") or f.name.endswith(("_test.py", ".test.ts", ".test.js", ".spec.ts", ".spec.js")) or "tests" in f.parts


def _py_imports(f: Path, mods: dict[str, str]) -> list[str]:
    """Project files a Python file imports (by module name)."""
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names += [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            while n and n not in mods:
                n = n.rpartition(".")[0]
            if n and mods[n] not in found and mods[n] != str(f.name):
                found.append(mods[n])
    return found[:8]
