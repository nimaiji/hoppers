"""Tests for hoppers.toolchain."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

import hoppers as hop
from hoppers import toolchain as tc
from hoppers.core.message import ToolCall
from hoppers.toolchain.http import parse_brave, parse_duckduckgo, parse_tavily
from hoppers.toolchain.web import html_to_text


def by_name(tools):
    return {t.name: t for t in tools}


# -- files -------------------------------------------------------------------


async def test_file_roundtrip_and_edit(tmp_path):
    ft = by_name(tc.FileTools(tmp_path).tools())
    assert "Wrote" in await ft["write_file"].run({"path": "a/b.txt", "content": "one\ntwo\nthree\n"})
    out = await ft["read_file"].run({"path": "a/b.txt"})
    assert "    2  two" in out
    await ft["edit_file"].run({"path": "a/b.txt", "old": "two", "new": "2"})
    assert (tmp_path / "a/b.txt").read_text() == "one\n2\nthree\n"
    with pytest.raises(ValueError, match="not found"):
        await ft["edit_file"].run({"path": "a/b.txt", "old": "zzz", "new": "x"})
    await ft["write_file"].run({"path": "a/b.txt", "content": "one\n", "append": True})
    assert (tmp_path / "a/b.txt").read_text().endswith("three\none\n")


async def test_edit_requires_unique_match(tmp_path):
    ft = by_name(tc.FileTools(tmp_path).tools())
    await ft["write_file"].run({"path": "x.txt", "content": "aa aa"})
    with pytest.raises(ValueError, match="2 times"):
        await ft["edit_file"].run({"path": "x.txt", "old": "aa", "new": "b"})
    await ft["edit_file"].run({"path": "x.txt", "old": "aa", "new": "b", "replace_all": True})
    assert (tmp_path / "x.txt").read_text() == "b b"


async def test_sandbox_blocks_escape(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    ft = by_name(tc.FileTools(root).tools())
    for bad in ("../secret.txt", str(outside), "a/../../secret.txt"):
        with pytest.raises(PermissionError, match="outside"):
            await ft["read_file"].run({"path": bad})
    (root / "link").symlink_to(outside)
    with pytest.raises(PermissionError, match="outside"):
        await ft["read_file"].run({"path": "link"})


async def test_read_only_and_delete_optin(tmp_path):
    assert set(by_name(tc.FileTools(tmp_path, read_only=True).tools())) == {
        "read_file", "list_dir", "find_files", "grep"}
    assert "delete_file" not in by_name(tc.FileTools(tmp_path).tools())
    ft = by_name(tc.FileTools(tmp_path, allow_delete=True).tools())
    (tmp_path / "x").write_text("1")
    await ft["delete_file"].run({"path": "x"})
    assert not (tmp_path / "x").exists()


async def test_list_find_grep(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.py").write_text("def hello():\n    pass\n")
    (tmp_path / "notes.md").write_text("hello world\n")
    (tmp_path / ".hidden").write_text("hello")
    ft = by_name(tc.FileTools(tmp_path).tools())
    listing = await ft["list_dir"].run({"recursive": True})
    assert "src/m.py" in listing and ".hidden" not in listing
    assert (await ft["find_files"].run({"pattern": "*.py"})).strip() == "src/m.py"
    g = await ft["grep"].run({"pattern": "hello", "glob": "*.py"})
    assert g.strip() == "src/m.py:1: def hello():"


# -- shell -------------------------------------------------------------------


def test_shell_is_opt_in(tmp_path):
    with pytest.raises(PermissionError, match="off by default"):
        tc.ShellTools(tmp_path)


async def test_run_command_and_cwd(tmp_path):
    st = by_name(tc.ShellTools(tmp_path, allow_execution=True).tools())
    out = await st["run_command"].run({"command": "pwd && echo hi >&2; exit 3"})
    assert str(tmp_path.resolve()) in out and "hi" in out and "[exit code 3]" in out


async def test_run_command_timeout_kills_group(tmp_path):
    st = tc.ShellTools(tmp_path, allow_execution=True, timeout=0.5)
    out = await st.run_command("sleep 30")
    assert "timed out" in out


async def test_allowlist(tmp_path):
    st = tc.ShellTools(tmp_path, allow_execution=True, allowed_commands=["echo"])
    assert "hello" in await st.run_command("echo hello")
    with pytest.raises(PermissionError, match="not allowed"):
        await st.run_command("rm -rf /")
    out = await st.run_command("echo a && echo b")  # no shell: && is just an argument
    assert "a && echo b" in out


async def test_run_python_and_output_cap(tmp_path):
    st = tc.ShellTools(tmp_path, allow_execution=True, max_output=50)
    assert "6" in await st.run_python("print(2*3)")
    out = await st.run_python("print('x' * 500)")
    assert "truncated" in out
    err = await st.run_python("raise SystemExit(2)")
    assert "[exit code 2]" in err


# -- web / http --------------------------------------------------------------

PAGE = """<html><head><title>Hi there</title><style>p{}</style></head><body>
<nav><a href="/about">About</a></nav><script>var x=1</script>
<h1>Main &amp; title</h1><article><p>First para.</p><ul><li>one</li><li>two</li></ul></article>
<a href="https://other.test/x">Other</a></body></html>"""


def mock_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_html_to_text():
    title, text, links = html_to_text(PAGE, "https://site.test/p")
    assert title == "Hi there"
    assert "# Main & title" in text and "- one" in text and "var x" not in text
    assert ("About", "https://site.test/about") in links


async def test_fetch_url_text_selector_links():
    def handler(req):
        return httpx.Response(200, html=PAGE)

    w = tc.WebTools(allow_private=True, client=mock_client(handler))
    out = await w.fetch_url("https://site.test/p", include_links=True)
    assert "Title: Hi there" in out and "First para." in out and "https://site.test/about" in out
    sel = await w.fetch_url("https://site.test/p", selector="article")
    assert "First para." in sel and "Other" not in sel
    assert "no elements match" in await w.fetch_url("https://site.test/p", selector="table")


async def test_fetch_url_json_and_errors():
    def handler(req):
        if req.url.path == "/j":
            return httpx.Response(200, json={"a": 1})
        if req.url.path == "/bin":
            return httpx.Response(200, content=b"\x00", headers={"content-type": "image/png"})
        return httpx.Response(404, text="nope")

    w = tc.WebTools(allow_private=True, client=mock_client(handler))
    assert '"a": 1' in await w.fetch_url("https://s.test/j")
    assert "not text" in await w.fetch_url("https://s.test/bin")
    assert (await w.fetch_url("https://s.test/x")).startswith("404")


async def test_ssrf_guard_and_redirects():
    w = tc.WebTools(client=mock_client(lambda req: httpx.Response(200, text="admin")))
    with pytest.raises(tc.BlockedURL, match="private"):
        await w.fetch_url("http://127.0.0.1/")
    with pytest.raises(tc.BlockedURL, match="private"):
        await w.fetch_url("http://localhost:8080/")
    with pytest.raises(tc.BlockedURL, match="http"):
        await w.fetch_url("file:///etc/passwd")
    # a public IP literal redirecting to loopback must be refused at the second hop
    def h2(req):
        if req.url.host == "8.8.8.8":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})
        return httpx.Response(200, text="admin")
    with pytest.raises(tc.BlockedURL, match="private"):
        await tc.WebTools(client=mock_client(h2)).fetch_url("http://8.8.8.8/")


async def test_http_request_allowlist_headers_and_body_cap():
    seen = {}

    def handler(req):
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = req.content
        return httpx.Response(200, json={"ok": True, "pad": "x" * 100})

    h = tc.HttpTools(
        allowed_hosts=["api.test"], headers={"Authorization": "Bearer k"},
        allow_private=True, client=mock_client(handler), max_chars=60,
    )
    out = await h.http_request("https://api.test/v1", method="post", json_body={"q": 1})
    assert out.startswith("200") and "truncated" in out
    assert seen["auth"] == "Bearer k" and json.loads(seen["body"]) == {"q": 1}
    with pytest.raises(tc.BlockedURL, match="allowed hosts"):
        await h.http_request("https://evil.test/")
    with pytest.raises(ValueError, match="method"):
        await h.http_request("https://api.test/", method="TRACE")


async def test_download_byte_cap():
    def handler(req):
        return httpx.Response(200, text="a" * 5000)

    w = tc.WebTools(allow_private=True, max_bytes=100, client=mock_client(handler))
    out = await w.fetch_url("https://s.test/")
    assert "byte limit" in out and "a" * 101 not in out and "a" * 100 in out


# -- search ------------------------------------------------------------------


def test_search_parsers():
    ddg = ('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fex.test%2Fp&rut=1">Ex <b>T</b></a>'
           '<a class="result__snippet" href="x">A snippet</a>')
    assert parse_duckduckgo(ddg) == [{"title": "Ex T", "url": "https://ex.test/p", "snippet": "A snippet"}]
    assert parse_brave({"web": {"results": [{"title": "t", "url": "u", "description": "d"}]}})[0]["snippet"] == "d"
    assert parse_tavily({"results": [{"title": "t", "url": "u", "content": "c"}]})[0]["snippet"] == "c"


async def test_search_backends_with_mock(monkeypatch):
    def handler(req):
        if "brave" in req.url.host:
            assert req.headers["x-subscription-token"] == "k"
            return httpx.Response(200, json={"web": {"results": [{"title": "T", "url": "https://u", "description": "D"}]}})
        return httpx.Response(200, json={"results": [{"title": "T2", "url": "https://u2", "content": "C"}]})

    s = tc.SearchTools("brave", api_key="k", client=mock_client(handler))
    assert "1. T\n   https://u" in await s.web_search("q")
    assert "T2" in await tc.SearchTools("tavily", api_key="k", client=mock_client(handler)).web_search("q")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="BRAVE_API_KEY"):
        tc.SearchTools("brave")


# -- pdf ---------------------------------------------------------------------

MD = """# Report

Intro with **bold**, *italic*, `code` and a [link](https://x.test).

- one
  - nested
- two

1. first
2. second

> quoted

```python
print("a < b")
```

| a | b |
|---|---|
| 1 | 2 |

---
Done & dusted.
"""


async def test_markdown_to_pdf_and_read_back(tmp_path):
    p = tc.PdfTools(tmp_path)
    out = await p.markdown_to_pdf("out/r.pdf", markdown=MD, title="T")
    assert "out/r.pdf" in out
    data = (tmp_path / "out/r.pdf").read_bytes()
    assert data.startswith(b"%PDF")
    text = await p.read_pdf("out/r.pdf")
    for needle in ("Report", "nested", "second", "quoted", "a < b", "Done & dusted"):
        assert needle in text, needle


async def test_pdf_from_source_and_errors(tmp_path):
    (tmp_path / "n.md").write_text("# Hi")
    p = tc.PdfTools(tmp_path)
    await p.markdown_to_pdf("n.pdf", source="n.md")
    assert (tmp_path / "n.pdf").exists()
    with pytest.raises(ValueError, match="exactly one"):
        await p.markdown_to_pdf("n.pdf")
    with pytest.raises(ValueError, match=".pdf"):
        await p.markdown_to_pdf("n.txt", markdown="x")
    with pytest.raises(PermissionError):
        await p.markdown_to_pdf("../n.pdf", markdown="x")


# -- data --------------------------------------------------------------------


async def test_csv_and_json(tmp_path):
    (tmp_path / "p.csv").write_text("name,age,city\nAnn,31,Paris\nBob,25,Rome\nCy,40,Paris\n")
    (tmp_path / "d.json").write_text(json.dumps({"users": [{"name": "Ann"}, {"name": "Bob"}]}))
    d = tc.DataTools(tmp_path)
    out = await d.read_csv("p.csv", where=["age > 30", "city == Paris"], sort_by="age", descending=True)
    assert out.splitlines()[:3] == ["name,age,city", "Cy,40,Paris", "Ann,31,Paris"]
    contains = await d.read_csv("p.csv", where=["city ~ ar"])
    assert "Ann,31,Paris" in contains and "Bob" not in contains
    assert "count=3 min=25 max=40" in await d.csv_stats("p.csv", "age")
    assert "Paris (2)" in await d.csv_stats("p.csv", "city")
    assert (await d.csv_stats("p.csv")).startswith("3 rows")
    assert "Bob" in await d.json_query("d.json", "users.1")
    assert "users" in await d.json_query("d.json")
    with pytest.raises(ValueError, match="no column"):
        await d.read_csv("p.csv", where=["zip > 1"])


# -- calc / clock / kv -------------------------------------------------------


async def test_calculate_is_safe():
    c = tc.CalcTools()
    assert await c.calculate("(3 + 4) * 2 ** 3") == "56"
    assert await c.calculate("sqrt(16) + max(1, 2)") == "6"
    for bad in ("__import__('os').system('x')", "open('f')", "(1).__class__", "9**9**9", "1/0", "x + 1", "[1][0]"):
        with pytest.raises(ValueError):
            await c.calculate(bad)


async def test_dice_seeded():
    a, b = tc.CalcTools(seed=1), tc.CalcTools(seed=1)
    assert await a.roll_dice("3d6+2") == await b.roll_dice("3d6+2")
    assert "= " in await a.roll_dice("d20")
    with pytest.raises(ValueError):
        await a.roll_dice("1000d6")


async def test_clock_with_injected_now():
    clock = tc.ClockTools(now=lambda: datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc))
    assert (await clock.current_time("UTC")).startswith("2026-03-01T12:00:00+0000")
    assert "2026-03-01T13:00:00+0100" in await clock.current_time("Europe/Paris")
    assert "2026-03-02T14:00:00" in await clock.add_time(days=1, hours=2)
    assert "2026-03-01T04:30" in await clock.convert_time("2026-03-01T12:30", "America/Los_Angeles")
    with pytest.raises(ValueError, match="timezone"):
        await clock.current_time("Mars/Base")


async def test_kv_store_shared_and_persistent(tmp_path):
    path = tmp_path / "kv.json"
    s = tc.KeyValueStore(path, max_items=2)
    t = by_name(s.tools())
    await t["kv_set"].run({"key": "npc/ann", "value": "at the gate"})
    await t["kv_set"].run({"key": "npc/bob", "value": "asleep"})
    with pytest.raises(ValueError, match="full"):
        await t["kv_set"].run({"key": "x", "value": "y"})
    assert await t["kv_get"].run({"key": "npc/ann"}) == "at the gate"
    assert (await t["kv_list"].run({"prefix": "npc/"})).splitlines() == ["npc/ann", "npc/bob"]
    assert tc.KeyValueStore(path).get("npc/bob") == "asleep"  # reloaded
    await t["kv_delete"].run({"key": "npc/bob"})
    assert tc.KeyValueStore(path).get("npc/bob") is None


# -- integration with the registry -------------------------------------------


async def test_tools_work_in_registry(tmp_path):
    reg = hop.ToolRegistry(tc.default_tools(tmp_path))
    sess = object()
    ok = await reg.run(ToolCall(name="calculate", args={"expression": "2+2"}, id="1"), sess)  # type: ignore[arg-type]
    assert ok.content == "4" and not ok.failed
    bad = await reg.run(ToolCall(name="read_file", args={"path": "../etc/passwd"}, id="2"), sess)  # type: ignore[arg-type]
    assert bad.failed and "outside the working directory" in bad.content
    # string numbers from the model are coerced
    w = await reg.run(ToolCall(name="write_file", args={"path": "a.txt", "content": "x"}, id="3"), sess)  # type: ignore[arg-type]
    assert not w.failed
    r = await reg.run(ToolCall(name="read_file", args={"path": "a.txt", "max_lines": "5"}, id="4"), sess)  # type: ignore[arg-type]
    assert "x" in r.content


def test_default_tools_names(tmp_path):
    names = {t.name for t in tc.default_tools(tmp_path)}
    assert {"read_file", "fetch_url", "markdown_to_pdf", "read_csv", "calculate", "current_time"} <= names
    assert not names & {"run_command", "run_python", "http_request", "web_search", "kv_set"}
    ro = {t.name for t in tc.default_tools(tmp_path, read_only=True)}
    assert "write_file" not in ro and "markdown_to_pdf" not in ro
