"""Trim chat history and tool payloads to stay within the model context window."""

from __future__ import annotations

import os

# Cerebras llama3.1-8b (and similar) — total context including input + output
MODEL_MAX_CONTEXT_TOKENS = 131_000
# Headroom for system prompt, tool schemas, and the reply we generate
DEFAULT_RESERVE_TOKENS = 12_000
DEFAULT_CHARS_PER_TOKEN = 4

DEFAULT_MAX_TURNS = 80
DEFAULT_TOOL_RESULT_MAX_CHARS = 4_000


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return max(1, int(raw))


def max_context_tokens() -> int:
    return _env_int("CONTEXT_MAX_TOKENS", MODEL_MAX_CONTEXT_TOKENS)


def context_reserve_tokens() -> int:
    return _env_int("CONTEXT_RESERVE_TOKENS", DEFAULT_RESERVE_TOKENS)


def chars_per_token() -> int:
    return _env_int("CONTEXT_CHARS_PER_TOKEN", DEFAULT_CHARS_PER_TOKEN)


def history_token_budget() -> int:
    return max(1, max_context_tokens() - context_reserve_tokens())


def max_context_chars() -> int:
    """Char budget for stored history. CONTEXT_MAX_CHARS overrides token math."""
    if os.getenv("CONTEXT_MAX_CHARS", "").strip():
        return _env_int("CONTEXT_MAX_CHARS", history_token_budget() * chars_per_token())
    return history_token_budget() * chars_per_token()


def max_turns() -> int:
    return _env_int("CONTEXT_MAX_TURNS", DEFAULT_MAX_TURNS)


def max_tool_result_chars() -> int:
    return _env_int("TOOL_RESULT_MAX_CHARS", DEFAULT_TOOL_RESULT_MAX_CHARS)


def truncate_text(text: str, limit: int, *, suffix: str = "\n...[truncated]") -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    keep = max(0, limit - len(suffix))
    return text[:keep] + suffix


def message_chars(msg: dict) -> int:
    content = msg.get("content") or ""
    size = len(content) if isinstance(content, str) else len(str(content))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        size += len(fn.get("name") or "")
        size += len(fn.get("arguments") or "")
    return size


def history_chars(messages: list[dict]) -> int:
    return sum(message_chars(m) for m in messages)


def _split_turns(messages: list[dict]) -> tuple[dict, list[list[dict]]]:
    if not messages:
        return {}, []
    system = messages[0] if messages[0].get("role") == "system" else {}
    rest = messages[1:] if messages[0].get("role") == "system" else messages
    turns: list[list[dict]] = []
    current: list[dict] = []
    for msg in rest:
        if msg.get("role") == "user" and current:
            turns.append(current)
            current = []
        current.append(msg)
    if current:
        turns.append(current)
    return system, turns


def trim_history(
    messages: list[dict],
    *,
    max_chars: int | None = None,
    max_turns_limit: int | None = None,
) -> list[dict]:
    """Keep system prompt and the newest turns that fit the char/turn budgets."""
    if not messages:
        return messages

    max_chars = max_chars if max_chars is not None else max_context_chars()
    max_turns_limit = (
        max_turns_limit if max_turns_limit is not None else max_turns()
    )

    system, turns = _split_turns(messages)
    if not turns:
        return messages

    kept: list[list[dict]] = []
    total = message_chars(system) if system else 0

    for turn in reversed(turns):
        turn_size = sum(message_chars(m) for m in turn)
        if len(kept) >= max_turns_limit:
            break
        if kept and total + turn_size > max_chars:
            break
        kept.append(turn)
        total += turn_size

    kept.reverse()
    out: list[dict] = []
    if system:
        out.append(system)
    for turn in kept:
        out.extend(turn)
    return out


def shrink_tool_results(messages: list[dict], limit: int | None = None) -> list[dict]:
    """Truncate tool role contents in place (returns new list)."""
    limit = limit if limit is not None else max_tool_result_chars()
    out: list[dict] = []
    for msg in messages:
        if msg.get("role") != "tool":
            out.append(msg)
            continue
        content = msg.get("content") or ""
        if isinstance(content, str) and len(content) > limit:
            msg = {**msg, "content": truncate_text(content, limit)}
        out.append(msg)
    return out
