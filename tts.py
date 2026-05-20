import os

import numpy as np
import sounddevice as sd
from kokoro import KPipeline

# Kokoro outputs at 24 kHz
SAMPLE_RATE = 24000
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"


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
