import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

SAMPLE_RATE = 16000
DEFAULT_MODEL = "Qwen/Qwen3-ASR-0.6B"


def _device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class Qwen3ASR:
    """Qwen3-ASR speech-to-text via the official qwen-asr package."""

    def __init__(self, model_id: str = DEFAULT_MODEL):
        device_map, dtype = _device_and_dtype()
        device_label = "cuda" if device_map == "cuda:0" else device_map

        print(f"Loading {model_id} (device={device_label})...")
        self._model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=1,
        )
        print("Qwen3-ASR ready.")

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a float32 audio array sampled at 16 kHz."""
        results = self._model.transcribe(
            audio=(audio.astype(np.float32), SAMPLE_RATE),
            language=None,
            return_time_stamps=False,
        )
        return results[0].text.strip()
