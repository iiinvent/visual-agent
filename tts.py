import os
import re

import numpy as np
import sounddevice as sd
from kokoro import KPipeline

# Kokoro outputs at 24 kHz
SAMPLE_RATE = 24000
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"

# R10, R100,000.00, ZAR 1,500.50 → "10 rand", "100000 rand and 50 cents", etc.
_AMOUNT = r"(\d{1,3}(?:[,\s]\d{3})*|\d+)"
_CENTS = r"(?:\.(\d{1,2}))?"
_CURRENCY_RE = re.compile(
    rf"\b(?:ZAR|R)\s*{_AMOUNT}{_CENTS}\b",
    re.IGNORECASE,
)


def _format_rand(amount_raw: str, cents_raw: str | None) -> str:
    amount = re.sub(r"[,\s]", "", amount_raw)
    if cents_raw is not None:
        cents_val = int(cents_raw.ljust(2, "0")[:2])
        if cents_val:
            return f"{amount} rand and {cents_val} cents"
    return f"{amount} rand"


_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def normalize_for_speech(text: str) -> str:
    """Expand currency and times for natural TTS (avoids phonemizer colon issues)."""
    text = _CURRENCY_RE.sub(
        lambda m: _format_rand(m.group(1), m.group(2)),
        text,
    )
    text = _TIME_RE.sub(r"\1 \2", text)
    return text


class KokoroTTS:
    """Kokoro local text-to-speech engine."""

    def __init__(self, voice: str = "af_heart", lang_code: str = "a"):
        # lang_code: 'a' = American English, 'b' = British English
        print(f"Loading Kokoro TTS (voice={voice})...")
        repo_id = os.getenv("KOKORO_REPO_ID", KOKORO_REPO_ID)
        self._pipe = KPipeline(lang_code=lang_code, repo_id=repo_id)
        self.voice = voice
        self.sample_rate = SAMPLE_RATE
        print("Kokoro TTS ready.")

    def synthesize(self, text: str) -> np.ndarray:
        text = normalize_for_speech(text)
        chunks = [
            audio
            for _, _, audio in self._pipe(text, voice=self.voice)
            if audio is not None and len(audio) > 0
        ]
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

    def speak(self, text: str):
        audio = self.synthesize(text)
        if audio.size:
            sd.play(audio.astype(np.float32), self.sample_rate)
            sd.wait()
