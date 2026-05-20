import queue

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHUNK_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_MS / 1000)


class VAD:
    """Energy-based Voice Activity Detector with pre-roll and hold-off."""

    def __init__(
        self,
        speech_threshold: float = 0.015,
        silence_duration: float = 0.8,
        min_speech_duration: float = 0.3,
        pre_roll_duration: float = 0.3,
    ):
        self.speech_threshold = speech_threshold
        self.silence_chunks = int(silence_duration * 1000 / CHUNK_MS)
        self.min_speech_chunks = int(min_speech_duration * 1000 / CHUNK_MS)
        self.pre_roll_chunks = int(pre_roll_duration * 1000 / CHUNK_MS)

    def process(self, audio_queue: queue.Queue) -> np.ndarray | None:
        """Block until a speech segment ends. Returns the audio or None if too short."""
        pre_roll: list[np.ndarray] = []
        speech_buffer: list[np.ndarray] = []
        in_speech = False
        silence_count = 0

        while True:
            chunk: np.ndarray = audio_queue.get().flatten()
            rms = float(np.sqrt(np.mean(chunk**2)))
            is_speech = rms > self.speech_threshold

            if not in_speech:
                pre_roll.append(chunk)
                if len(pre_roll) > self.pre_roll_chunks:
                    pre_roll.pop(0)
                if is_speech:
                    in_speech = True
                    speech_buffer = list(pre_roll)
                    silence_count = 0
            else:
                speech_buffer.append(chunk)
                if not is_speech:
                    silence_count += 1
                    if silence_count >= self.silence_chunks:
                        if len(speech_buffer) >= self.min_speech_chunks:
                            return np.concatenate(speech_buffer)
                        in_speech = False
                        silence_count = 0
                        speech_buffer = []
                else:
                    silence_count = 0


class AudioCapture:
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._queue: queue.Queue = queue.Queue()
        self._stream = None

    def _callback(self, indata, frames, time, status):
        self._queue.put(indata.copy())

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def drain(self):
        """Discard buffered audio (call after TTS playback to avoid echo)."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @property
    def queue(self) -> queue.Queue:
        return self._queue
