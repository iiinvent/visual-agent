"""
Vision agent: captures a camera frame and queries Gemini via OpenRouter.

Supports:
  - One-shot describe / question answering about what the camera sees
  - Background watch mode: periodically checks if a described condition is true
    and notifies via a callback when triggered.
"""

import base64
import os
import threading
from collections.abc import Callable

from openai import OpenAI

from camera import CameraCapture, CameraConfig

DEFAULT_MODEL = "google/gemini-2.5-flash-lite"


class VisionAgent:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        camera: CameraCapture | None = None,
    ):
        self._client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )
        self.model = model
        self._camera = camera or CameraCapture(CameraConfig.from_env())
        self._watch_thread: threading.Thread | None = None
        self._watch_stop = threading.Event()

    def _capture_frame_b64(self) -> str:
        """Return a JPEG frame from the camera encoded as base64."""
        jpeg = self._camera.read_jpeg_bytes()
        return base64.b64encode(jpeg).decode("utf-8")

    def describe(self, prompt: str = "Describe what you see in this image concisely.") -> str:
        """Capture one frame and return the model's answer to *prompt*."""
        print("[Vision] Capturing frame...")
        image_b64 = self._capture_frame_b64()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return response.choices[0].message.content.strip()

    def start_watch(
        self,
        condition: str,
        on_trigger: Callable[[str], None],
        interval_seconds: float = 5.0,
    ):
        """
        Periodically capture frames and check whether *condition* is met.
        Calls *on_trigger(description)* when the model says yes.
        """
        self.stop_watch()
        self._watch_stop.clear()

        check_prompt = (
            f"Look at this image. The user wants to be alerted when: '{condition}'. "
            "First, briefly describe what you see (1 sentence). "
            "Then on a new line write exactly 'ALERT: YES' if the condition is met, "
            "or 'ALERT: NO' if it is not."
        )

        def _loop():
            while not self._watch_stop.is_set():
                try:
                    result = self.describe(check_prompt)
                    if "ALERT: YES" in result:
                        description = result.replace("ALERT: YES", "").strip()
                        on_trigger(description)
                except Exception as exc:
                    print(f"[Vision watch error] {exc}")
                self._watch_stop.wait(interval_seconds)

        self._watch_thread = threading.Thread(target=_loop, daemon=True)
        self._watch_thread.start()
        print(f"[Vision] Watch started: '{condition}' (every {interval_seconds}s)")

    def stop_watch(self):
        if self._watch_thread and self._watch_thread.is_alive():
            self._watch_stop.set()
            self._watch_thread.join(timeout=2)
            print("[Vision] Watch stopped.")
        self._watch_thread = None

    def release(self):
        self.stop_watch()
        self._camera.release()
