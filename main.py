"""
Continuous voice agent: Qwen3-ASR -> Cerebras LLM (+ camera / Exa web search) -> Kokoro TTS

Pipeline per turn:
  1. VAD waits for speech, captures until silence
  2. Qwen3-ASR transcribes the audio
  3. Cerebras decides whether to call look_at_camera, then streams the reply
  4. Sentences are queued to Kokoro TTS and played in a background thread
  5. After TTS finishes, the mic queue is drained to avoid echo

Watch mode: "watch for <X>" starts background camera monitoring with TTS alerts.
"""

import quiet  # noqa: F401 — must run before torch/transformers/kokoro imports

import os
import queue
import re
import signal
import sys
import threading

from dotenv import load_dotenv

load_dotenv()

from audio import AudioCapture, VAD
from clock import format_local_datetime
from llm import CerebrasLLM
from search import ExaSearch
from stt import Qwen3ASR
from tts import KokoroTTS
from vision import VisionAgent

EXIT_PHRASES = {"exit", "quit", "goodbye", "bye", "stop", "that's all"}
SENTENCE_ENDERS = set(".!?")

_WATCH_PATTERNS = [
    re.compile(r"\bwatch\s+for\b(.+)", re.I),
    re.compile(r"\bkeep\s+an?\s+eye\s+on\b(.+)", re.I),
    re.compile(r"\balert\s+me\s+(?:when|if)\b(.+)", re.I),
    re.compile(r"\btell\s+me\s+when\b(.+)", re.I),
]

_STOP_WATCH_PHRASES = ["stop watching", "stop looking", "cancel watch", "stop alert"]


def _watch_condition(text: str) -> str | None:
    for pattern in _WATCH_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(1).strip().rstrip(".,!?")
    return None


def _is_stop_watch(text: str) -> bool:
    lower = text.lower()
    return any(p in lower for p in _STOP_WATCH_PHRASES)


def _tts_worker(tts: KokoroTTS, q: queue.Queue):
    while True:
        text = q.get()
        if text is None:
            break
        tts.speak(text)
        q.task_done()


def respond(llm: CerebrasLLM, tts: KokoroTTS, user_message: str):
    """Stream LLM reply (with optional camera tool) and speak by sentence."""
    sentence_queue: queue.Queue = queue.Queue()
    speaker = threading.Thread(
        target=_tts_worker, args=(tts, sentence_queue), daemon=True
    )
    speaker.start()

    buffer = ""
    print("Assistant: ", end="", flush=True)

    def on_tool_use(tool_name: str):
        if tool_name == "look_at_camera":
            sentence_queue.put("Let me take a look.")
        elif tool_name == "web_search":
            sentence_queue.put("Let me look that up.")

    for token in llm.stream_chat(user_message, on_tool_use=on_tool_use):
        print(token, end="", flush=True)
        buffer += token

        while True:
            idx = next(
                (i for i, ch in enumerate(buffer) if ch in SENTENCE_ENDERS), -1
            )
            if idx == -1:
                break
            sentence = buffer[: idx + 1].strip()
            buffer = buffer[idx + 1 :].lstrip()
            if sentence:
                sentence_queue.put(sentence)

    if buffer.strip():
        sentence_queue.put(buffer.strip())

    sentence_queue.put(None)
    speaker.join()
    print()


def main():
    print("Initializing voice agent...")

    stt = Qwen3ASR(model_id=os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"))
    tts = KokoroTTS(
        voice=os.getenv("KOKORO_VOICE", "af_heart"),
        lang_code=os.getenv("KOKORO_LANG", "a"),
    )
    vision = VisionAgent(model=os.getenv("VISION_MODEL", "google/gemini-2.5-flash-lite"))
    exa = ExaSearch()
    llm = CerebrasLLM(
        model=os.getenv("CEREBRAS_MODEL", "llama3.1-8b"),
        vision=vision,
        search=exa,
    )
    if exa.enabled:
        print("Web search enabled (Exa).")
    else:
        print("Web search disabled (set EXA_API_KEY in .env to enable).")
    print(f"Session date: {format_local_datetime()}")

    capture = AudioCapture()
    vad = VAD()
    capture.start()

    running = True

    def _on_watch_trigger(description: str):
        msg = f"Alert! I can see that: {description}"
        print(f"\n[Vision alert] {description}")
        tts.speak(msg)

    def shutdown(sig, frame):
        nonlocal running
        running = False
        print("\nShutting down...")
        vision.release()
        capture.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)

    print("\nVoice agent ready. Speak to begin. Press Ctrl+C to quit.\n")
    tts.speak("Voice agent ready. How can I help you?")
    capture.drain()

    while running:
        print("[Listening...]")
        audio = vad.process(capture.queue)

        if audio is None or len(audio) == 0:
            continue

        print("[Transcribing...]")
        transcript = stt.transcribe(audio)

        if not transcript:
            print("[Empty transcript, skipping]")
            continue

        print(f"You: {transcript}")

        normalized = transcript.lower().strip().rstrip(".,!?")
        if normalized in EXIT_PHRASES:
            tts.speak("Goodbye!")
            vision.release()
            break

        if _is_stop_watch(transcript):
            vision.stop_watch()
            tts.speak("I've stopped watching.")
            capture.drain()
            continue

        condition = _watch_condition(transcript)
        if condition:
            vision.start_watch(condition, on_trigger=_on_watch_trigger)
            tts.speak(f"Got it. I'll keep an eye out and alert you when: {condition}.")
            capture.drain()
            continue

        respond(llm, tts, transcript)
        capture.drain()


if __name__ == "__main__":
    main()
