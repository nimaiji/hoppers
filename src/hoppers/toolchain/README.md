# hoppers.toolchain

Built-in tools for Hoppers agents. Every group is a small class; `.tools()` returns ordinary
`hop.Tool` objects, so they work anywhere a tool does (`App(tools=...)`, `ToolRegistry`).
All tools are `async`, return strings, and report problems as exceptions, which Hoppers turns
into a failed result the agent can read and react to.

```python
import hoppers as hop
from hoppers import toolchain

tools = toolchain.default_tools("./workspace")
tools += toolchain.ShellTools("./workspace", allow_execution=True,
                              allowed_commands=["python", "git"]).tools()
tools += toolchain.KeyValueStore().tools()      # shared notes between agents
```

## Groups

| Class | Tools | Extra needed |
| --- | --- | --- |
| `FileTools(root)` | `read_file` `write_file` `edit_file` `list_dir` `find_files` `grep` (`delete_file` opt-in) | none |
| `ShellTools(root, allow_execution=True)` | `run_command` `run_python` | none |
| `WebTools()` | `fetch_url` (text, links, CSS selector) | `web` for `selector` |
| `HttpTools(allowed_hosts=...)` | `http_request` | none |
| `SearchTools(backend)` | `web_search` (DuckDuckGo, Brave, Tavily) | API key for Brave/Tavily |
| `PdfTools(root)` | `markdown_to_pdf` `read_pdf` | `pdf` |
| `DataTools(root)` | `read_csv` `csv_stats` `json_query` | none |
| `CalcTools(seed=)` | `calculate` `roll_dice` | none |
| `ClockTools(now=)` | `current_time` `convert_time` `add_time` | none |
| `KeyValueStore(path=)` | `kv_set` `kv_get` `kv_list` `kv_delete` | none |

`default_tools(root)` returns files, web, PDF (if installed), data, calc and clock. It leaves out
shell, `http_request`, search and the key-value store, because each needs a choice from you.

Extras: `pip install 'hoppers[web]'`, `'hoppers[pdf]'`, or `'hoppers[toolchain]'` for all.
PDF output is pure Python (reportlab), so no system libraries; its built-in fonts cover Latin text only.

## Safety model

- **Files and data.** Paths resolve against one root. `..`, absolute paths outside it, and symlinks
  pointing out are refused. `read_only=True` drops every write tool. Writes are atomic and capped.
- **Shell and Python.** Off unless you pass `allow_execution=True`. The child runs in the root with
  a trimmed environment, a timeout (the whole process group is killed), and an output cap. With
  `allowed_commands` the command runs without a shell, so `&&`, pipes and redirects do not work,
  and only listed programs start. These are guard rails, not a sandbox: the child runs as your
  user. For untrusted models or code, run the whole process in a container.
- **Network.** `fetch_url` and `http_request` only speak http(s), refuse private, loopback and
  link-local addresses (checked on every redirect hop), cap the download, and can be limited to
  `allowed_hosts`. `HttpTools(headers=...)` adds credentials the model never sees. A DNS-rebinding
  race between check and connect is not covered.
- **Calculator.** Parses arithmetic with `ast`; no `eval`.

## Notes for games and research

- `ClockTools(now=game_clock)` gives every character the same simulated time.
- `CalcTools(seed=...)` makes dice reproducible.
- `KeyValueStore` is a blackboard shared by every session in the same process. It does not cross
  processes, so with the zmq queue each worker would hold its own copy.
- Tools share one pooled `httpx` client per class; call `await tool_group.aclose()` when done.
- `SearchTools("duckduckgo")` scrapes DuckDuckGo's HTML page and can break or rate-limit; use
  Brave or Tavily for steady research runs. The Brave and Tavily request shapes are covered by
  mock tests only, not live calls.
