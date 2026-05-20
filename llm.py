from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from cerebras.cloud.sdk import Cerebras

from clock import get_local_datetime, session_date_context
from context import (
    history_chars,
    max_context_chars,
    max_tool_result_chars,
    max_turns,
    shrink_tool_results,
    truncate_text,
    trim_history,
)

if TYPE_CHECKING:
    from search import ExaSearch
    from vision import VisionAgent

DEFAULT_MODEL = "llama3.1-8b"
MAX_TOOL_ROUNDS = 3
KNOWLEDGE_CUTOFF_YEAR = 2024

_SYSTEM_BASE = (
    "You are a helpful voice assistant. Your built-in knowledge is current only through "
    f"{KNOWLEDGE_CUTOFF_YEAR}; treat anything after that year or any time-sensitive fact as "
    "potentially outdated unless you verify with a tool.\n\n"
    "You have access to a live camera via the look_at_camera tool. "
    "You cannot see the physical world without that tool.\n\n"
    "Always call look_at_camera before answering when:\n"
    "- The user asks about anything visible (what they are doing, holding, wearing, eating, smoking, "
    "drinking, or about the room around them).\n"
    "- You are not certain about their surroundings or current activity.\n"
    "- You are concerned about their wellbeing, safety, comfort, or whether they look okay.\n"
    "- The answer depends on the present moment and you do not already have a fresh camera observation "
    "from this same turn.\n\n"
    "Do not guess about what the user is doing or how they look. "
    "If you would say you cannot see, are unsure, or would need to check, use the camera first.\n\n"
)

_SYSTEM_WEB_SEARCH = (
    "You also have web_search for up-to-date or uncertain factual knowledge (news, prices, weather, "
    f"sports scores, product releases, laws, public figures, events after {KNOWLEDGE_CUTOFF_YEAR}, or any "
    "detail you are not confident about).\n\n"
    "Call web_search before answering when:\n"
    "- The user asks about current events, recent news, or anything time-sensitive.\n"
    f"- You would need information from {KNOWLEDGE_CUTOFF_YEAR + 1} onward, or you are unsure of the facts.\n"
    "- The answer depends on live or frequently changing data (markets, schedules, outages, elections).\n\n"
    "Set needs_fresh_data to true for breaking news, live scores, stock prices, or other data that "
    "changes within hours. Leave it false for stable facts that still need a web check.\n\n"
    "Use look_at_camera for what is in front of the user; use web_search for the wider world. "
    "You may call both in one turn if needed.\n\n"
)

_SYSTEM_DATETIME = (
    "You have get_local_datetime to read the current local date and time when the user asks "
    "or you need to confirm what day or time it is now.\n\n"
)

_SYSTEM_TAIL = (
    "Keep final replies concise and natural for spoken conversation. "
    "Never use markdown, bullet points, numbered lists, emojis, chinese characters, or any other special characters. "
    "Write as you would speak. "
    "For South African money, say amounts in words (e.g. '10 rand', '50 cents'), not symbols like R10 or ZAR 100,000."
)


def _build_system_prompt(*, web_search: bool, today_context: str | None = None) -> str:
    parts: list[str] = [_SYSTEM_BASE]
    if today_context:
        parts.append(f"{today_context}\n\n")
    parts.append(_SYSTEM_DATETIME)
    if web_search:
        parts.append(_SYSTEM_WEB_SEARCH)
    parts.append(_SYSTEM_TAIL)
    return "".join(parts)

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for current or uncertain factual information. "
            f"Use for news, recent events, prices, weather, or anything after {KNOWLEDGE_CUTOFF_YEAR}."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Specific search query, e.g. '2026 NBA finals winner' or 'weather San Francisco today'.",
                },
                "needs_fresh_data": {
                    "type": "boolean",
                    "description": (
                        "True for breaking or fast-changing data (live scores, markets, outages). "
                        "False for stable facts that still need verification."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

GET_LOCAL_DATETIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_local_datetime",
        "description": (
            "Get the current local date, time, day of week, and timezone. "
            "Use when the user asks what time or day it is, or you need the present moment."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

LOOK_AT_CAMERA_TOOL = {
    "type": "function",
    "function": {
        "name": "look_at_camera",
        "description": (
            "Capture a live camera frame and analyze it. "
            "Use whenever visual information is needed to answer accurately or check on the user."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": (
                        "What to determine from the image, e.g. "
                        "'Is the person smoking?' or 'Does the user look unwell?'"
                    ),
                }
            },
            "required": ["question"],
        },
    },
}


class CerebrasLLM:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        system_prompt: str | None = None,
        vision: VisionAgent | None = None,
        search: ExaSearch | None = None,
    ):
        self._client = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
        self.model = model
        self._vision = vision
        self._search = search if search and search.enabled else None
        if system_prompt is None:
            system_prompt = _build_system_prompt(
                web_search=self._search is not None,
                today_context=session_date_context(),
            )
        self._history: list[dict] = [{"role": "system", "content": system_prompt}]
        self._max_context_chars = max_context_chars()
        self._max_turns = max_turns()
        self._tool_result_max_chars = max_tool_result_chars()

    def _messages_for_api(self) -> list[dict]:
        trimmed = trim_history(
            self._history,
            max_chars=self._max_context_chars,
            max_turns_limit=self._max_turns,
        )
        return shrink_tool_results(trimmed, self._tool_result_max_chars)

    def _trim_history(self) -> None:
        before = len(self._history)
        self._history = trim_history(
            self._history,
            max_chars=self._max_context_chars,
            max_turns_limit=self._max_turns,
        )
        self._history = shrink_tool_results(self._history, self._tool_result_max_chars)
        if len(self._history) < before:
            print(
                f"[Context] Trimmed history to {len(self._history) - 1} messages "
                f"({history_chars(self._history)} chars, "
                f"limit {self._max_context_chars})."
            )

    def stream_chat(
        self,
        user_message: str,
        *,
        on_tool_use: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Run tool loop if needed, then stream the assistant reply."""
        self._history.append({"role": "user", "content": user_message})
        self._trim_history()

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=self._messages_for_api(),
                tools=self._tools(),
                tool_choice="auto",
            )
            message = response.choices[0].message

            if not message.tool_calls:
                text = (message.content or "").strip()
                if text:
                    self._history.append({"role": "assistant", "content": text})
                    yield text
                self._trim_history()
                return

            self._history.append(_assistant_tool_message(message))

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                if on_tool_use:
                    on_tool_use(name)
                result = self._run_tool(name, tool_call.function.arguments)
                self._history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": truncate_text(
                            result, self._tool_result_max_chars
                        ),
                    }
                )

        yield from self._stream_final_reply()
        self._trim_history()

    def _stream_final_reply(self) -> Iterator[str]:
        full = ""
        with self._client.chat.completions.create(
            model=self.model,
            messages=self._messages_for_api(),
            stream=True,
        ) as stream:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if not delta or not delta.content:
                    continue
                full += delta.content
                yield delta.content

        self._history.append({"role": "assistant", "content": full})

    def _tools(self) -> list[dict]:
        tools = [LOOK_AT_CAMERA_TOOL, GET_LOCAL_DATETIME_TOOL]
        if self._search is not None:
            tools.append(WEB_SEARCH_TOOL)
        return tools

    def _run_tool(self, name: str, arguments: str) -> str:
        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            args = {}

        if name == "look_at_camera":
            if self._vision is None:
                return "Camera is not available."
            question = args.get("question") or (
                "Describe what you see, focusing on the person and anything they are doing."
            )
            try:
                return self._vision.describe(question)
            except Exception as exc:
                return f"Camera error: {exc}"

        if name == "web_search":
            if self._search is None:
                return "Web search is not available."
            query = (args.get("query") or "").strip()
            if not query:
                return "Web search requires a non-empty query."
            fresh = bool(args.get("needs_fresh_data", False))
            return self._search.search(query, fresh=fresh)

        if name == "get_local_datetime":
            return get_local_datetime()

        return f"Unknown tool: {name}"

    def clear_history(self):
        system = self._history[0]
        self._history = [system]


def _assistant_tool_message(message) -> dict:
    tool_calls = [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in message.tool_calls
    ]
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": tool_calls,
    }
