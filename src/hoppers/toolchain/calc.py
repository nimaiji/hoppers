"""Safe calculator and dice."""

from __future__ import annotations

import ast
import math
import operator
import random
import re

from hoppers.tools import Tool

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log,
    "log10": math.log10, "log2": math.log2, "exp": math.exp, "abs": abs, "round": round,
    "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "sum": lambda *a: sum(a),
}
_CONST = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_NODES = 200


def safe_eval(expression: str) -> float | int:
    """Evaluate arithmetic without ``eval``. Raises ``ValueError`` on anything else."""
    if len(expression) > 500:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"bad expression: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        raise ValueError("expression too complex")

    def ev(n: ast.AST) -> float | int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in _CONST:
            return _CONST[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 1000 or abs(a) > 1e100 and b > 10):
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"not allowed: {ast.dump(n)[:60]}")

    try:
        return ev(tree)
    except (ZeroDivisionError, OverflowError, TypeError) as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc


_DICE = re.compile(r"^\s*(\d*)d(\d+)\s*(?:([+-])\s*(\d+))?\s*$", re.I)


class CalcTools:
    """``calculate`` and ``roll_dice``.

    Parameters
    ----------
    seed:
        Seed the dice for reproducible games and tests.  The generator is
        shared by every call on this instance.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    async def calculate(self, expression: str) -> str:
        """Evaluate an arithmetic expression like '(3 + 4) * 2 ** 3' or 'sqrt(2) * pi'. Supports sqrt, sin, cos, tan, log, exp, abs, round, min, max, floor, ceil."""
        value = safe_eval(expression)
        if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
            value = int(value)
        return str(value)

    async def roll_dice(self, spec: str = "1d20") -> str:
        """Roll dice written like '2d6+3' or 'd20'. Returns each roll and the total."""
        m = _DICE.match(spec)
        if not m:
            raise ValueError(f"cannot read {spec!r}; use NdS or NdS+M, like 2d6+3")
        n, sides = int(m.group(1) or 1), int(m.group(2))
        mod = int(m.group(4) or 0) * (-1 if m.group(3) == "-" else 1)
        if not 1 <= n <= 100 or not 2 <= sides <= 1000:
            raise ValueError("use 1-100 dice with 2-1000 sides")
        rolls = [self.rng.randint(1, sides) for _ in range(n)]
        total = sum(rolls) + mod
        extra = f" {'+' if mod > 0 else '-'} {abs(mod)}" if mod else ""
        return f"{spec.strip()}: {rolls}{extra} = {total}"

    def tools(self) -> list[Tool]:
        return [Tool(self.calculate, name="calculate"), Tool(self.roll_dice, name="roll_dice")]
