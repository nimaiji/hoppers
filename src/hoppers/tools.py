"""Tool pillar: Hoppers' own tool definition, registry, and failure-safe run."""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import inspect
import types
import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, overload

from hoppers.core.message import ToolCall
from hoppers.refs import Refs

if TYPE_CHECKING:
    from hoppers.core.session import Session


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class Tool:
    """A named action the model can call.

    Build one with the :func:`tool` decorator, or directly from a function
    and an explicit JSON schema.

    Parameters
    ----------
    func:
        The function to run.  Sync or async.  It receives the model's
        arguments as keyword arguments.
    name:
        The name the model calls.  Defaults to ``func.__name__``.
    description:
        What the tool does, shown to the model.  Defaults to the docstring.
    parameters:
        JSON Schema (an ``object`` schema) for the arguments.  Defaults to
        a schema derived from *func*'s signature and type hints.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self.func = func
        self.name: str = name or func.__name__
        self.description: str = (
            description if description is not None else inspect.getdoc(func) or ""
        )
        self._signature = inspect.signature(func)
        self._hints = _type_hints(func)
        self.parameters: dict[str, Any] = (
            parameters if parameters is not None else _schema_for(self._signature, self._hints)
        )
        self.is_async: bool = inspect.iscoroutinefunction(func)

    async def run(self, args: Mapping[str, Any]) -> Any:
        """Call the function with *args* and return its raw result.

        Simple type mismatches are coerced the way models often get them
        wrong (``"3"`` for an ``int``).  Missing or unknown arguments raise
        ``TypeError``.  Sync functions run in a worker thread so they do not
        block the event loop.
        """
        kwargs = self._coerce(dict(args))
        self._signature.bind(**kwargs)  # TypeError on missing / unknown args
        if self.is_async:
            return await self.func(**kwargs)
        return await asyncio.to_thread(self.func, **kwargs)

    def _coerce(self, args: dict[str, Any]) -> dict[str, Any]:
        for key, value in args.items():
            hint = self._hints.get(key)
            if hint is not None:
                args[key] = _coerce_value(value, hint)
        return args

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the wrapped function directly."""
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Tool(name={self.name!r})"


@overload
def tool(func: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *, name: str | None = None, description: str | None = None
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    func: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a :class:`Tool`.

    The schema comes from the type hints; the description from the
    docstring.  Use bare (``@tool``) or with options
    (``@tool(name="say")``).
    """
    if func is not None:
        return Tool(func, name=name, description=description)

    def wrap(f: Callable[..., Any]) -> Tool:
        return Tool(f, name=name, description=description)

    return wrap


# ---------------------------------------------------------------------------
# Schema from type hints
# ---------------------------------------------------------------------------

_SIMPLE: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
    list: "array",
    tuple: "array",
    set: "array",
}


def _type_hints(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        hints = typing.get_type_hints(func)
    except Exception:  # noqa: BLE001 — unresolved forward refs
        hints = {}
    hints.pop("return", None)
    return hints


def _schema_for(sig: inspect.Signature, hints: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or pname == "self":
            continue
        schema = _json_schema(hints.get(pname, Any))
        if param.default is not param.empty:
            if param.default is None or isinstance(param.default, (str, int, float, bool)):
                schema = {**schema, "default": param.default}
        else:
            required.append(pname)
        props[pname] = schema
    out: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


def _json_schema(hint: Any) -> dict[str, Any]:
    if hint is Any or hint is inspect.Parameter.empty:
        return {}
    if hint in _SIMPLE:
        return {"type": _SIMPLE[hint]}
    if hint is type(None):
        return {"type": "null"}
    if inspect.isclass(hint) and issubclass(hint, enum.Enum):
        return {"enum": [m.value for m in hint]}

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is typing.Annotated:
        schema = _json_schema(args[0])
        extra = [a for a in args[1:] if isinstance(a, str)]
        return {**schema, "description": extra[0]} if extra else schema
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return _json_schema(options[0])
        return {"anyOf": [_json_schema(a) for a in options]}
    if origin in (list, set, tuple, Sequence, typing.Sequence):
        item = args[0] if args else Any
        schema: dict[str, Any] = {"type": "array"}
        if item is not Any and item is not Ellipsis:
            schema["items"] = _json_schema(item)
        return schema
    if origin in (dict, Mapping, typing.Mapping):
        return {"type": "object"}
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        sub_hints = _type_hints(hint)
        props = {f.name: _json_schema(sub_hints.get(f.name, Any)) for f in dataclasses.fields(hint)}
        req = [
            f.name
            for f in dataclasses.fields(hint)
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        ]
        out = {"type": "object", "properties": props}
        if req:
            out["required"] = req
        return out
    return {}


def _coerce_value(value: Any, hint: Any) -> Any:
    origin = typing.get_origin(hint)
    if origin is typing.Annotated:
        return _coerce_value(value, typing.get_args(hint)[0])
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(hint) if a is not type(None)]
        if value is None or len(options) != 1:
            return value
        hint = options[0]
    try:
        if hint is int and isinstance(value, str):
            return int(value.strip())
        if hint is int and isinstance(value, float) and value.is_integer():
            return int(value)
        if hint is float and isinstance(value, (int, str)) and not isinstance(value, bool):
            return float(value)
        if hint is bool and isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        if hint is str and isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if inspect.isclass(hint) and issubclass(hint, enum.Enum) and not isinstance(value, hint):
            return hint(value)
    except (ValueError, TypeError):
        return value
    return value


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ToolResult:
    """The outcome of a single tool invocation.

    Attributes
    ----------
    name:
        The tool name that was called.
    tool_call_id:
        The id from the model's tool call, so the runtime can answer it in
        history.
    content:
        The tool's return value as a string, or the error message on failure.
    failed:
        ``True`` when the tool raised, timed out, or was not found.
    """

    name: str
    tool_call_id: str | None
    content: str
    failed: bool = False


# ---------------------------------------------------------------------------
# Built-in change_role tool
# ---------------------------------------------------------------------------

# The name used to look the built-in up in the registry.
_CHANGE_ROLE_NAME = "change_role"


def _make_change_role_tool() -> Tool:
    """Return the built-in change_role tool.

    The function is a no-op placeholder: ``ToolRegistry`` intercepts calls
    to this name and executes them directly on the session.  It exists so
    the model sees the right schema.
    """

    def change_role(role: str, instruction: str | None = None) -> str:  # noqa: ARG001
        return ""

    return Tool(
        change_role,
        name=_CHANGE_ROLE_NAME,
        description=(
            "Change the role of the current session. "
            "Pass 'instruction' to also update the session's instruction; "
            "omit it to leave the instruction unchanged."
        ),
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ToolRegistry:
    """A registry of tools with failure-safe async execution.

    Parameters
    ----------
    tools:
        Caller-supplied :class:`Tool` instances (plain functions are
        wrapped with :func:`tool`).  The built-in ``change_role`` is always
        present and does not need to be passed here.
    timeout:
        Maximum seconds for a single tool call.  ``None`` means no limit.
    refs:
        Optional :class:`~hoppers.refs.Refs`.  ``{{scheme:name}}`` in a
        tool call's string arguments is expanded before the tool runs; a
        reference that cannot be expanded fails the call with a message.
    change_role:
        Offer the built-in ``change_role`` tool.  Default ``True``.  Turn it
        off when sessions never change role, so a request carries no tool
        at all (some reasoning models refuse function tools).
    """

    def __init__(
        self,
        tools: Sequence[Tool | Callable[..., Any]] = (),
        *,
        timeout: float | None = None,
        refs: Refs | None = None,
        change_role: bool = True,
    ) -> None:
        self._timeout = timeout
        self._refs = refs
        self._change_role = change_role
        self._tools: dict[str, Tool] = {}

        # Always register the built-in. Callers may also pass a tool named
        # "change_role", but run() intercepts that name and executes the
        # built-in path on the session; the caller tool is never invoked.
        if change_role:
            _builtin = _make_change_role_tool()
            self._tools[_builtin.name] = _builtin

        for t in tools:
            t = t if isinstance(t, Tool) else Tool(t)
            if t.name != _CHANGE_ROLE_NAME:
                self._tools[t.name] = t

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get(self, name: str) -> Tool:
        """Return the tool registered under *name*.

        Raises
        ------
        KeyError
            If no tool with that name is registered.
        """
        return self._tools[name]

    @property
    def tools(self) -> list[Tool]:
        """All registered tools, in the order the model sees them."""
        return list(self._tools.values())

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def run(
        self, tool_call: ToolCall | Mapping[str, Any], session: Session
    ) -> ToolResult:
        """Run the tool named in *tool_call* and return a :class:`ToolResult`.

        A failed invocation (exception, timeout, or unknown name) is captured
        in the result; nothing propagates to the caller.

        Parameters
        ----------
        tool_call:
            A :class:`~hoppers.core.message.ToolCall`, or a mapping with
            ``name``, ``args`` and optionally ``id``.
        session:
            The session for which the tool is being run.  The built-in
            ``change_role`` mutates it in place.
        """
        if not isinstance(tool_call, ToolCall):
            tool_call = ToolCall(
                name=tool_call["name"],
                args=dict(tool_call.get("args") or {}),
                id=tool_call.get("id") or None,
            )
        name, args, call_id = tool_call.name, tool_call.args, tool_call.id

        # -- built-in change_role handled directly (session not visible to model) --
        if name == _CHANGE_ROLE_NAME and self._change_role:
            return await self._run_change_role(args, call_id, session)

        # -- caller tool --
        if name not in self._tools:
            return ToolResult(
                name=name,
                tool_call_id=call_id,
                content=f"Unknown tool {name!r}. Known tools: {sorted(self._tools)}.",
                failed=True,
            )

        try:
            if self._refs is not None:
                args = self._refs.expand(args)
            raw = await asyncio.wait_for(self._tools[name].run(args), timeout=self._timeout)
            return ToolResult(name=name, tool_call_id=call_id, content=str(raw))
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                name=name,
                tool_call_id=call_id,
                content=f"{type(exc).__name__}: {exc}",
                failed=True,
            )

    async def _run_change_role(
        self,
        args: dict[str, Any],
        call_id: str | None,
        session: Session,
    ) -> ToolResult:
        try:
            role: str = args["role"]
            instruction: str | None = args.get("instruction")
            session.change_role(role)
            if instruction is not None:
                session.instruction = instruction
            msg = f"Role changed to {role!r}."
            if instruction is not None:
                msg += " Instruction updated."
            return ToolResult(name=_CHANGE_ROLE_NAME, tool_call_id=call_id, content=msg)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                name=_CHANGE_ROLE_NAME,
                tool_call_id=call_id,
                content=f"{type(exc).__name__}: {exc}",
                failed=True,
            )

    def __repr__(self) -> str:  # pragma: no cover
        return f"ToolRegistry(tools={sorted(self._tools)}, timeout={self._timeout})"
