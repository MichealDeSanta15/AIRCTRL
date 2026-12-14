"""The engine: one object that owns every thread and the frame→input pipeline.

Lifecycle
    engine = Engine(config)
    engine.start()          # spawns capture + inference + mapping threads
    engine.snapshot()       # thread-safe UI read
    engine.stop()

Threads
    capture   — camera → newest frame only
    inference — newest frame → FrameState (pose + hands)
    mapping   — FrameState → signals → VirtualPad → backend, at a fixed 60 Hz

The mapping thread is deliberately independent of inference. If tracking stutters,
input keeps running on the newest state instead of freezing mid-movement.
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import AutoCalibrator, Calibration
from .capture import Capture
from .features import FeatureBuilder
from .gestures import GestureLibrary, GestureTracker, frame_vector
from .input_backend import InputBackend, create_backend
from .mapping import MappingRuntime, Profile
from .paths import data_dir as default_data_dir
from .paths import models_dir
from .props import PropEngine
from .signals import SignalBus, SignalEngine
from .tracker import Tracker
from .types import FrameState, VirtualPad

MODELS = models_dir()


@dataclass
class EngineConfig:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    process_width: int = 960
    pose_model: str = "pose_landmarker_lite.task"
    hand_roi: bool = True
    backend: str = "vigem"
    map_hz: float = 60.0
    data_dir: Path = field(default_factory=default_data_dir)
    calibration_file: str = "calibration.json"
    gestures_file: str = "gestures.json"
    mirror: bool = True


@dataclass
class Snapshot:
    """Immutable view of engine state for the UI thread."""

    frame: np.ndarray | None = None
    state: FrameState | None = None
    signals: dict[str, float] = field(default_factory=dict)
    confidences: dict[str, float] = field(default_factory=dict)
    pad: VirtualPad = field(default_factory=VirtualPad)
    feats: dict[str, float] = field(default_factory=dict)
    infer_ms: float = 0.0
    capture_fps: float = 0.0
    map_hz: float = 0.0
    latency_ms: float = 0.0
    backend: str = ""
    backend_status: str = ""
    running: bool = False
    recording: str | None = None
    active_modes: set[str] = field(default_factory=set)
    gesture_scores: dict[str, float] = field(default_factory=dict)
    suggestions: dict[str, float] = field(default_factory=dict)
    centering: bool = False  # True while learning the neutral pose
    neutral: dict[str, float] = field(default_factory=dict)
    legs_visible: bool = False
    axis_input: dict[str, float] = field(default_factory=dict)
    axis_output: dict[str, float] = field(default_factory=dict)
    sensitivity: float = 1.0
    smoothing: float = 1.0


class Engine:
    def __init__(self, cfg: EngineConfig | None = None, profile: Profile | None = None):
        self.cfg = cfg or EngineConfig()
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)

        self.calib = Calibration.load(self.cfg.data_dir / self.cfg.calibration_file)
        self.auto = AutoCalibrator()
        self.bus = SignalBus(self.calib)
        self.signal_engine = SignalEngine(self.bus)
        self.features = FeatureBuilder()
        self.props = PropEngine()
        self.gesture_lib = GestureLibrary(self.cfg.data_dir / self.cfg.gestures_file)
        self.gesture_tracker = GestureTracker(self.gesture_lib)

        self.profile = profile or Profile()
        self.mapper = MappingRuntime(self.profile, self.cfg.map_hz)
        self.mapper.sensitivity = self.calib.sensitivity
        self.mapper.smoothing = self.calib.smoothing

        self.capture: Capture | None = None
        self.tracker: Tracker | None = None
        self.backend: InputBackend = create_backend(self.cfg.backend)

        self._threads: list[threading.Thread] = []
        self._running = threading.Event()
        self._panic = threading.Event()
        self._lock = threading.Lock()

        # Shared state (written by threads, read by UI)
        self._state: FrameState = FrameState()
        self._state_ts = 0.0
        self._pad = VirtualPad()
        self._map_hz = 0.0
        self._latency = 0.0
        self._feats: dict[str, float] = {}
        self._gesture_scores: dict[str, float] = {}
        self._last_error = ""

        self.enabled = True

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._running.is_set():
            return
        # A previous stop() closed the backend, and a closed backend silently drops
        # every input. Recreate it on start so Stop → Start actually works.
        if getattr(self.backend, "_pad", None) is None and self.backend.name != "null":
            with contextlib.suppress(Exception):
                self.backend.close()
            self.backend = create_backend(self.cfg.backend)
        self.capture = Capture(
            self.cfg.camera_index,
            self.cfg.width,
            self.cfg.height,
            self.cfg.fps,
            self.cfg.process_width,
        )
        self.capture.start()
        self.tracker = Tracker(
            MODELS, pose_model=self.cfg.pose_model, hand_roi=self.cfg.hand_roi
        )
        self.mapper = MappingRuntime(self.profile, self.cfg.map_hz)
        self.mapper.sensitivity = self.calib.sensitivity
        self.mapper.smoothing = self.calib.smoothing

        self._running.set()
        self._threads = [
            threading.Thread(target=self._inference_loop, name="inference", daemon=True),
            threading.Thread(target=self._mapping_loop, name="mapping", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._running.clear()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        if self.capture:
            self.capture.close()
            self.capture = None
        if self.tracker:
            self.tracker.close()
            self.tracker = None
        try:
            self.backend.neutral()
            self.backend.close()
        except Exception:
            pass

    def panic(self) -> None:
        """Neutralise output immediately. Bound to a global hotkey."""
        self._panic.set()
        with contextlib.suppress(Exception):
            self.backend.neutral()
        self.enabled = False

    def recenter(self) -> None:
        """Start a fresh neutral capture on the next ticks."""
        self.mapper.recenter()

    def set_response(self, sensitivity: float | None = None, smoothing: float | None = None) -> None:
        """Live response shaping from the tuning UI, persisted to calibration."""
        if sensitivity is not None:
            self.mapper.sensitivity = float(sensitivity)
            self.calib.sensitivity = float(sensitivity)
        if smoothing is not None:
            self.mapper.smoothing = float(smoothing)
            self.calib.smoothing = float(smoothing)
        with contextlib.suppress(Exception):
            self.calib.save(self.cfg.data_dir / self.cfg.calibration_file)

    def resume(self) -> None:
        self._panic.clear()
        self.enabled = True

    @property
    def running(self) -> bool:
        return self._running.is_set()

    # ------------------------------------------------------------------ threads

    def _inference_loop(self) -> None:
        assert self.capture is not None and self.tracker is not None
        last_seq = -1
        while self._running.is_set():
            frame, ts, seq = self.capture.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.001)
                continue
            last_seq = seq
            try:
                state = self.tracker.process(frame, ts)
            except Exception as exc:
                self._last_error = f"tracker: {exc}"
                time.sleep(0.01)
                continue
            state.fps = self.capture.fps
            with self._lock:
                self._state = state
                self._state_ts = time.perf_counter()

    def _mapping_loop(self) -> None:
        period = 1.0 / self.cfg.map_hz
        next_t = time.perf_counter()
        hz_ema = 0.0
        dt = period

        while self._running.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.002, next_t - now))
                continue
            dt = max(1e-4, now - (next_t - period))
            next_t += period
            if next_t < now - period:  # fell behind badly: resync instead of spinning
                next_t = now + period

            with self._lock:
                state = self._state
                state_ts = self._state_ts
            if state is None:
                continue

            try:
                feats = self.features.build(state)
                self.signal_engine.update(state, feats)
                sig = self.bus.snapshot()
                prop_out = self.props.update(state, sig, dt)
                sig.update(prop_out)

                if self.gesture_lib.recording or self.gesture_lib.gestures:
                    vec = frame_vector(feats, state.hands)
                    gest = self.gesture_tracker.update(vec, state.ts)
                    for name, score in gest.items():
                        sig[f"gesture.{name}"] = score
                    self._gesture_scores = self.gesture_tracker.lib.scores

                self.auto.observe(feats)

                pad = self.mapper.tick(sig, dt) if self.enabled else VirtualPad()
                if self.enabled:
                    self.backend.send(pad)
                else:
                    self.backend.neutral()
            except Exception as exc:
                # A mapper bug must never kill input: report it, neutralise the pad so
                # the game isn't stuck holding a button, and carry on next tick.
                self._last_error = f"mapper: {exc}"
                with contextlib.suppress(Exception):
                    self.backend.neutral()
                pad = VirtualPad()
                feats = {}
                sig = {}

            hz_ema = 1.0 / dt if hz_ema == 0 else 0.9 * hz_ema + 0.1 / dt
            with self._lock:
                self._pad = pad
                self._feats = feats
                self._map_hz = hz_ema
                self._latency = (now - state_ts) * 1000.0

    # ------------------------------------------------------------------ UI

    def snapshot(self) -> Snapshot:
        with self._lock:
            state = self._state
            pad = self._pad
            feats = dict(self._feats)
            latency = self._latency
            hz = self._map_hz
        return Snapshot(
            frame=state.frame if state else None,
            state=state,
            signals=self.bus.snapshot(),
            confidences=self.bus.confidences(),
            pad=pad,
            feats=feats,
            infer_ms=state.infer_ms if state else 0.0,
            capture_fps=self.capture.fps if self.capture else 0.0,
            map_hz=hz,
            latency_ms=latency,
            backend=self.backend.name,
            backend_status=self.backend.status,
            running=self.running,
            recording=self.gesture_lib.recording,
            active_modes=set(self.mapper.active_modes),
            gesture_scores=dict(self._gesture_scores),
            suggestions=self.auto.suggest() if self.auto.ready else {},
            centering=self.mapper.centering_active,
            neutral=self.mapper.centering.snapshot(),
            legs_visible=self.bus.get("body.legs", 0.0) > 0.5,
            axis_input=dict(self.mapper.last_input),
            axis_output=dict(self.mapper.last_output),
            sensitivity=self.mapper.sensitivity,
            smoothing=self.mapper.smoothing,
        )

    def set_profile(self, profile: Profile) -> None:
        self.mapper.release_all()
        self.profile = profile
        self.mapper = MappingRuntime(profile, self.cfg.map_hz)
        # Carry the response shaping over. Rebuilding the runtime without this silently
        # reset sensitivity/smoothing to 1.0 on every profile switch, while the
        # calibration file still claimed otherwise.
        self.mapper.sensitivity = self.calib.sensitivity
        self.mapper.smoothing = self.calib.smoothing
        self.backend.close()
        self.backend = create_backend(self.cfg.backend)

    def apply_calibration(self, calib: Calibration) -> None:
        self.calib = calib
        self.bus.calib = calib
        self.mapper.sensitivity = calib.sensitivity
        self.mapper.smoothing = calib.smoothing
        calib.save(self.cfg.data_dir / self.cfg.calibration_file)

    @property
    def error(self) -> str:
        return self._last_error
