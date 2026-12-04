"""Date and time tools, with an injectable clock for simulated worlds."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from hoppers.tools import Tool


def _zone(name: str):
    if name.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone {name!r}; use names like 'Europe/Paris'") from exc


class ClockTools:
    """``current_time``, ``convert_time`` and ``add_time``.

    Parameters
    ----------
    now:
        A function returning an aware ``datetime``.  Pass your game clock
        here so every character reads the same simulated time.  Defaults to
        the system clock.
    """

    def __init__(self, *, now: Callable[[], datetime] | None = None) -> None:
        self._now = now or (lambda: datetime.now(timezone.utc))

    def _parse(self, text: str, tz: str) -> datetime:
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"cannot read {text!r}; use ISO format like 2026-03-01T09:30") from exc
        return dt if dt.tzinfo else dt.replace(tzinfo=_zone(tz))

    async def current_time(self, timezone: str = "UTC") -> str:
        """The current date and time in an IANA timezone such as 'America/New_York'."""
        dt = self._now().astimezone(_zone(timezone))
        return dt.strftime("%Y-%m-%dT%H:%M:%S%z (%A)")

    async def convert_time(self, time: str, to_timezone: str, from_timezone: str = "UTC") -> str:
        """Convert an ISO time (like '2026-03-01T09:30') from one timezone to another."""
        dt = self._parse(time, from_timezone).astimezone(_zone(to_timezone))
        return dt.strftime("%Y-%m-%dT%H:%M:%S%z (%A)")

    async def add_time(
        self,
        time: str = "now",
        days: float = 0,
        hours: float = 0,
        minutes: float = 0,
        timezone: str = "UTC",
    ) -> str:
        """Add (or subtract, with negatives) days, hours and minutes to a time. Use 'now' for the current time."""
        base = self._now().astimezone(_zone(timezone)) if time == "now" else self._parse(time, timezone)
        out = base + timedelta(days=days, hours=hours, minutes=minutes)
        return out.strftime("%Y-%m-%dT%H:%M:%S%z (%A)")

    def tools(self) -> list[Tool]:
        return [Tool(f, name=f.__name__) for f in (self.current_time, self.convert_time, self.add_time)]
