"""Capture thread: camera discovery + newest-frame-only ring.

Design note: we never queue frames. A queue turns a 200 ms tracking hiccup into
2 seconds of lag forever after. We keep the newest frame and drop the rest, so
latency is constant and the mapper always sees "now".
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class CameraInfo:
    index: int
    width: int
    height: int
    fps: float
    name: str


def list_cameras(probe: int = 5) -> list[CameraInfo]:
    """Probe indices 0..probe-1 for a working camera. Slow (~0.1 s each), run off-thread."""
    found: list[CameraInfo] = []
    for i in range(probe):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        found.append(CameraInfo(i, w, h, fps, f"Camera {i}"))
        cap.release()
    return found


class Capture:
    def __init__(
        self,
        index: int = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 60,
        process_width: int = 960,
    ):
        self.index = index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.process_width = process_width

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self.fps = 0.0
        self.actual_width = 0
        self.actual_height = 0
        self.actual_fps = 0.0
        self.error: str | None = None

    def open(self) -> bool:
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error = f"cannot open camera {self.index}"
            return False

        # Order matters. Many USB webcams refuse 1080p60 unless MJPG is negotiated
        # *before* the resolution: with the default YUY2 format the link is bandwidth
        # capped and you silently get 30 fps no matter what you ask for.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Record what we actually got, not what we asked for: the UI must not claim
        # 60 fps when the hardware settled on 30.
        self.actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        self.actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        self._cap = cap
        return True

    def start(self) -> None:
        if self._cap is None and not self.open():
            raise RuntimeError(self.error)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        ema_fps = 0.0
        last = time.perf_counter()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            now = time.perf_counter()
            dt = now - last
            last = now
            if dt > 1e-6:
                inst = 1.0 / dt
                ema_fps = inst if ema_fps == 0 else 0.9 * ema_fps + 0.1 * inst

            # Downscale once here: MediaPipe is faster and the UI doesn't need 1080p.
            if frame.shape[1] > self.process_width:
                scale = self.process_width / frame.shape[1]
                frame = cv2.resize(
                    frame,
                    (self.process_width, int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            with self._lock:
                self._frame = frame
                self._ts = now
                self._seq += 1
                self.fps = ema_fps

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        with self._lock:
            return self._frame, self._ts, self._seq

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
