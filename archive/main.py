"""
Continuous voice agent: Qwen3-ASR -> Cerebras LLM -> Kokoro TTS

Pipeline per turn:
  1. VAD waits for speech, captures until silence
  2. Qwen3-ASR transcribes the audio
  3. Cerebras streams the reply token by token
  4. Sentences are queued to Kokoro TTS and played in a background thread
  5. After TTS finishes, the mic queue is drained to avoid echo
"""

import os
import queue
import signal
import sys
import threading

from dotenv import load_dotenv

from audio import AudioCapture, VAD
from llm import CerebrasLLM
from stt import Qwen3ASR
from tts import KokoroTTS

load_dotenv()

EXIT_PHRASES = {"exit", "quit", "goodbye", "bye", "stop", "that's all"}
SENTENCE_ENDERS = set(".!?")


def _tts_worker(tts: KokoroTTS, q: queue.Queue):
    while True:
        text = q.get()
        if text is None:
            break
        tts.speak(text)
        q.task_done()


def respond(llm: CerebrasLLM, tts: KokoroTTS, user_message: str):
    """Stream LLM reply and speak sentence by sentence in a background thread."""
    sentence_queue: queue.Queue = queue.Queue()
    speaker = threading.Thread(
        target=_tts_worker, args=(tts, sentence_queue), daemon=True
    )
    speaker.start()

    buffer = ""
    print("Assistant: ", end="", flush=True)

    for token in llm.stream_chat(user_message):
        print(token, end="", flush=True)
        buffer += token

        # Flush complete sentences to TTS immediately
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

    sentence_queue.put(None)  # signal worker to stop
    speaker.join()
    print()


def main():
    print("Initializing voice agent...")

    stt = Qwen3ASR(model_id=os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"))
    tts = KokoroTTS(
        voice=os.getenv("KOKORO_VOICE", "af_heart"),
        lang_code=os.getenv("KOKORO_LANG", "a"),
    )
    llm = CerebrasLLM(model=os.getenv("CEREBRAS_MODEL", "llama3.1-8b"))

    capture = AudioCapture()
    vad = VAD()
    capture.start()

    running = True

    def shutdown(sig, frame):
        nonlocal running
        running = False
        print("\nShutting down...")
        capture.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)

    print("\nVoice agent ready. Speak to begin. Press Ctrl+C to quit.\n")
    tts.speak("Voice agent ready. How can I help you?")
    capture.drain()  # discard any echo from the greeting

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
            break

        respond(llm, tts, transcript)
        capture.drain()  # discard echo captured during TTS playback


if __name__ == "__main__":
    main()
