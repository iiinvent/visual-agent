"""Camera capture configuration and robust frame reading."""

from __future__ import annotations

import os
import platform
import sys
import time
from dataclasses import dataclass

import cv2


def _int_or_none(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    return int(value)


@dataclass
class CameraConfig:
    """Camera settings (from env or explicit values)."""

    device: int | None = None  # None = auto-probe 0..max_device
    backend: str | None = None  # avfoundation | default | auto
    width: int | None = None
    height: int | None = None
    max_device: int = 4
    warmup_frames: int = 10
    read_retries: int = 20
    retry_delay_s: float = 0.15
    jpeg_quality: int = 85

    @classmethod
    def from_env(cls) -> CameraConfig:
        device_raw = os.getenv("CAMERA_DEVICE", "").strip()
        return cls(
            device=int(device_raw) if device_raw != "" else None,
            backend=(os.getenv("CAMERA_BACKEND") or "").strip() or None,
            width=_int_or_none(os.getenv("CAMERA_WIDTH")),
            height=_int_or_none(os.getenv("CAMERA_HEIGHT")),
            max_device=int(os.getenv("CAMERA_MAX_DEVICE", "4")),
            warmup_frames=int(os.getenv("CAMERA_WARMUP_FRAMES", "10")),
            read_retries=int(os.getenv("CAMERA_READ_RETRIES", "20")),
            retry_delay_s=float(os.getenv("CAMERA_RETRY_DELAY_S", "0.15")),
            jpeg_quality=int(os.getenv("CAMERA_JPEG_QUALITY", "85")),
        )


def _backend_flag(name: str | None) -> int | None:
    if name is None or name == "auto":
        if platform.system() == "Darwin":
            return cv2.CAP_AVFOUNDATION
        return None
    mapping = {
        "avfoundation": cv2.CAP_AVFOUNDATION,
        "default": 0,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(
            f"Unknown CAMERA_BACKEND={name!r}. Use: auto, avfoundation, default"
        )
    return mapping[key]


def _open_device(device: int, backend: int | None) -> cv2.VideoCapture:
    if backend is not None and backend != 0:
        return cv2.VideoCapture(device, backend)
    return cv2.VideoCapture(device)


def _apply_capture_settings(cap: cv2.VideoCapture, config: CameraConfig) -> None:
    if config.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    if config.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    # Reduce internal buffering so read() returns fresher frames.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _read_frame_with_warmup(cap: cv2.VideoCapture, config: CameraConfig):
    for _ in range(config.warmup_frames):
        cap.grab()
    for _ in range(config.read_retries):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return frame
        time.sleep(config.retry_delay_s)
    return None


def probe_devices(config: CameraConfig | None = None) -> list[dict]:
    """List devices that open and return at least one frame."""
    config = config or CameraConfig.from_env()
    backends: list[int | None] = []
    primary = _backend_flag(config.backend)
    if primary is not None:
        backends.append(primary)
    if platform.system() == "Darwin" and primary != cv2.CAP_AVFOUNDATION:
        backends.append(cv2.CAP_AVFOUNDATION)
    backends.append(None)

    devices = (
        [config.device]
        if config.device is not None
        else list(range(config.max_device))
    )

    results = []
    seen: set[tuple[int | None, int]] = set()
    for backend in backends:
        for device in devices:
            key = (backend, device)
            if key in seen:
                continue
            seen.add(key)
            cap = _open_device(device, backend)
            try:
                if not cap.isOpened():
                    results.append(
                        {
                            "device": device,
                            "backend": backend,
                            "ok": False,
                            "error": "not opened",
                        }
                    )
                    continue
                _apply_capture_settings(cap, config)
                frame = _read_frame_with_warmup(cap, config)
                results.append(
                    {
                        "device": device,
                        "backend": backend,
                        "ok": frame is not None,
                        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        if frame is not None
                        else None,
                        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        if frame is not None
                        else None,
                    }
                )
            finally:
                cap.release()
    return results


class CameraCapture:
    """Keeps a single camera open for repeated captures."""

    def __init__(self, config: CameraConfig | None = None):
        self.config = config or CameraConfig.from_env()
        self._cap: cv2.VideoCapture | None = None
        self._device: int | None = None
        self._backend: int | None = None

    def _backends_to_try(self) -> list[int | None]:
        primary = _backend_flag(self.config.backend)
        backends: list[int | None] = []
        if primary is not None:
            backends.append(primary)
        if platform.system() == "Darwin" and primary != cv2.CAP_AVFOUNDATION:
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(None)
        return backends

    def _devices_to_try(self) -> list[int]:
        if self.config.device is not None:
            return [self.config.device]
        return list(range(self.config.max_device))

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return

        errors: list[str] = []
        for backend in self._backends_to_try():
            for device in self._devices_to_try():
                cap = _open_device(device, backend)
                if not cap.isOpened():
                    cap.release()
                    errors.append(f"device {device} backend {backend}: not opened")
                    continue
                _apply_capture_settings(cap, self.config)
                frame = _read_frame_with_warmup(cap, self.config)
                if frame is None:
                    cap.release()
                    errors.append(f"device {device} backend {backend}: no frame")
                    continue

                self._cap = cap
                self._device = device
                self._backend = backend
                backend_name = (
                    "avfoundation"
                    if backend == cv2.CAP_AVFOUNDATION
                    else str(backend)
                )
                print(
                    f"[Camera] Using device {device} "
                    f"(backend={backend_name}, "
                    f"{frame.shape[1]}x{frame.shape[0]})"
                )
                return

        hint = _permission_hint()
        detail = "; ".join(errors[-4:]) if errors else "no devices tried"
        raise RuntimeError(
            f"Cannot open camera. {detail}.{hint}"
        )

    def read_jpeg_bytes(self) -> bytes:
        self.open()
        assert self._cap is not None
        frame = _read_frame_with_warmup(self._cap, self.config)
        if frame is None:
            # Camera may have been unplugged; try reopening once.
            self.release()
            self.open()
            assert self._cap is not None
            frame = _read_frame_with_warmup(self._cap, self.config)
        if frame is None:
            raise RuntimeError(
                "Failed to read a frame from the camera. "
                "Check that no other app is using it exclusively."
                + _permission_hint()
            )
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode camera frame as JPEG")
        return buf.tobytes()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _permission_hint() -> str:
    if platform.system() != "Darwin":
        return ""
    app = "Terminal" if "Terminal" in sys.argv[0] or "python" in sys.argv[0] else "this app"
    return (
        " On macOS, grant camera access: System Settings → Privacy & Security "
        f"→ Camera → enable Terminal (or the app running Python). "
        "Then restart the terminal."
    )


def main() -> None:
    """CLI: python -m camera — probe cameras and save a test frame."""
    config = CameraConfig.from_env()
    print("Camera config:", config)
    print("\nProbing devices...")
    for row in probe_devices(config):
        status = "OK" if row["ok"] else "FAIL"
        print(
            f"  [{status}] device={row['device']} backend={row['backend']} "
            f"{row.get('width')}x{row.get('height')} {row.get('error', '')}"
        )

    print("\nCapturing test frame...")
    cam = CameraCapture(config)
    try:
        data = cam.read_jpeg_bytes()
        out = os.getenv("CAMERA_TEST_OUTPUT", "camera_test.jpg")
        with open(out, "wb") as f:
            f.write(data)
        print(f"Saved {out} ({len(data)} bytes)")
    finally:
        cam.release()


if __name__ == "__main__":
    main()
