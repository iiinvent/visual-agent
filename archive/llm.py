import os
from collections.abc import Iterator

from cerebras.cloud.sdk import Cerebras

DEFAULT_MODEL = "llama3.1-8b"

_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Keep responses concise and natural for spoken conversation. "
    "Never use markdown, bullet points, numbered lists, or special characters. "
    "Write as you would speak."
)


class CerebrasLLM:
    def __init__(self, model: str = DEFAULT_MODEL, system_prompt: str = _SYSTEM_PROMPT):
        self._client = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
        self.model = model
        self._history: list[dict] = [{"role": "system", "content": system_prompt}]

    def stream_chat(self, user_message: str) -> Iterator[str]:
        """Yield text tokens as they arrive from Cerebras."""
        self._history.append({"role": "user", "content": user_message})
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

    def clear_history(self):
        system = self._history[0]
        self._history = [system]
