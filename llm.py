from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from cerebras.cloud.sdk import Cerebras

if TYPE_CHECKING:
    from vision import VisionAgent

DEFAULT_MODEL = "llama3.1-8b"
MAX_TOOL_ROUNDS = 3

_SYSTEM_PROMPT = (
    "You are a helpful voice assistant with access to a live camera via the look_at_camera tool. "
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
    "Keep final replies concise and natural for spoken conversation. "
    "Never use markdown, bullet points, numbered lists, emojis, chinese characters, or special characters. "
    "Write as you would speak."
)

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
        system_prompt: str = _SYSTEM_PROMPT,
        vision: VisionAgent | None = None,
    ):
        self._client = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
        self.model = model
        self._vision = vision
        self._history: list[dict] = [{"role": "system", "content": system_prompt}]

    def stream_chat(
        self,
        user_message: str,
        *,
        on_tool_use: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Run tool loop if needed, then stream the assistant reply."""
        self._history.append({"role": "user", "content": user_message})

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=self._history,
                tools=[LOOK_AT_CAMERA_TOOL],
                tool_choice="auto",
            )
            message = response.choices[0].message

            if not message.tool_calls:
                text = (message.content or "").strip()
                if text:
                    self._history.append({"role": "assistant", "content": text})
                    yield text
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
                        "content": result,
                    }
                )

        yield from self._stream_final_reply()

    def _stream_final_reply(self) -> Iterator[str]:
        full = ""
        with self._client.chat.completions.create(
            model=self.model,
            messages=self._history,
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

    def _run_tool(self, name: str, arguments: str) -> str:
        if name != "look_at_camera":
            return f"Unknown tool: {name}"

        if self._vision is None:
            return "Camera is not available."

        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            args = {}

        question = args.get("question") or (
            "Describe what you see, focusing on the person and anything they are doing."
        )
        try:
            return self._vision.describe(question)
        except Exception as exc:
            return f"Camera error: {exc}"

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
