"""Local date and time for session context and the get_local_datetime tool."""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo


def _timezone() -> ZoneInfo:
    name = os.getenv("TZ", "").strip()
    if name:
        return ZoneInfo(name)
    return datetime.now().astimezone().tzinfo  # type: ignore[return-value]


def local_now() -> datetime:
    return datetime.now(_timezone())


def format_local_datetime(dt: datetime | None = None) -> str:
    """Human-readable local date and time for the LLM."""
    dt = dt or local_now()
    tz = dt.tzinfo
    tz_name = getattr(tz, "key", None) or str(tz)
    time_part = dt.strftime("%I:%M %p").lstrip("0")
    return f"{dt.strftime('%A, %B')} {dt.day}, {dt.year}, {time_part} ({tz_name})"


def session_date_context() -> str:
    """One-line context injected into the system prompt at startup."""
    return f"Today's local date and time (session start): {format_local_datetime()}."


def get_local_datetime() -> str:
    """Tool result: current local date and time."""
    return f"Current local date and time: {format_local_datetime()}."
