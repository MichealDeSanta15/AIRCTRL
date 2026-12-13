"""Few-shot custom gestures: DTW + kNN. No training, no GPU, no dataset.

Why this instead of "train a neural network": a user performs a move 3 times and
expects it to work *now*. DTW compares trajectories directly, so 3 examples are
genuinely enough, it runs in microseconds on CPU, and there is no training UI to
build. It also degrades honestly: if your second take is sloppy, recognition drops
and you can see it.

Representation
--------------
Each take becomes a sequence of *pose-invariant* frames:
  * hand joints expressed in a wrist-local, scale-normalised frame
  * a coarse body pose vector (arm extension, lean, crouch, knee bend)
  * derived velocities

That makes the same gesture recognisable whether you stand close or far, left or
right of frame.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import MIDDLE_MCP, WRIST, Hand

# --------------------------------------------------------------------------- frame


def hand_vector(hand: Hand) -> np.ndarray:
    """55-dim pose-invariant hand descriptor.

    Wrist-local and normalised by palm length, so it describes *shape* only.
    """
    w = hand.world
    palm = float(np.linalg.norm(w[MIDDLE_MCP] - w[WRIST]))
    palm = palm if palm > 1e-6 else 1.0
    pts = (w - w[WRIST]) / palm
    # 21 joints * 3 = 63, but z is noisy; weight x,y fully and z at 0.5
    flat = pts.reshape(-1)
    flat[2::3] *= 0.5
    return flat.astype(np.float32)


def body_vector(feats: dict[str, float]) -> np.ndarray:
    keys = (
        "body.lean.x", "body.lean.z", "body.torso_lean", "body.crouch",
        "body.stance", "body.knee_bend", "body.L.arm_ext", "body.R.arm_ext",
        "body.L.wrist_speed", "body.R.wrist_speed", "body.hip_rise_vel",
    )
    return np.array([feats.get(k, 0.0) for k in keys], dtype=np.float32)


def frame_vector(feats: dict[str, float], hands: dict[str, Hand]) -> np.ndarray:
    """One timestep of a gesture: 2 hands x 63 + 11 body features = 137 dims."""
    parts = [body_vector(feats)]
    for side in ("L", "R"):
        h = hands.get(side)
        vec = hand_vector(h) if h is not None else np.zeros(63, dtype=np.float32)
        parts.append(vec)
    return np.concatenate(parts)


# --------------------------------------------------------------------------- DTW


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.25) -> float:
    """Sakoe-Chiba banded DTW with normalised path cost.

    The band keeps cost O(n·w) instead of O(n²) and, more importantly, stops a
    short gesture from "stretching" to match an unrelated long one.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")
    band_w = max(int(abs(n - m)), int(band * max(n, m)), 3)
    big = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    big[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band_w)
        hi = min(m, i + band_w)
        for j in range(lo, hi + 1):
            d = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            big[i, j] = d + min(big[i - 1, j], big[i, j - 1], big[i - 1, j - 1])
    # Normalise by path length so long gestures aren't penalised for being long.
    return float(big[n, m] / (n + m))


def resample(seq: np.ndarray, n: int = 24) -> np.ndarray:
    """Resample a variable-length sequence to n frames (linear)."""
    if len(seq) == 0:
        return np.zeros((n, 1), dtype=np.float32)
    if len(seq) == 1:
        return np.repeat(seq, n, axis=0)
    idx = np.linspace(0, len(seq) - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    frac = (idx - lo)[:, None]
    return (seq[lo] * (1 - frac) + seq[hi] * frac).astype(np.float32)


# --------------------------------------------------------------------------- store


@dataclass
class Gesture:
    name: str
    templates: list[np.ndarray] = field(default_factory=list)  # resampled sequences
    created: float = field(default_factory=time.time)
    threshold: float = 0.9  # similarity below this never fires

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "created": self.created,
            "templates": [t.astype(float).tolist() for t in self.templates],
        }

    @classmethod
    def from_json(cls, raw: dict) -> Gesture:
        return cls(
            name=str(raw["name"]),
            threshold=float(raw.get("threshold", 0.9)),
            created=float(raw.get("created", time.time())),
            templates=[np.array(t, dtype=np.float32) for t in raw.get("templates", [])],
        )


class GestureLibrary:
    """Named gestures on disk, plus the live matcher."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.gestures: dict[str, Gesture] = {}
        self._buffer: list[np.ndarray] = []
        self._recording: str | None = None
        self._record_until = 0.0
        self.scores: dict[str, float] = {}
        if self.path and self.path.exists():
            self.load()

    # ------------------------------------------------------------------ storage

    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.gestures = {g["name"]: Gesture.from_json(g) for g in raw.get("gestures", [])}
        except (OSError, ValueError, KeyError):
            self.gestures = {}

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gestures": [g.to_json() for g in self.gestures.values()]}
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    # ------------------------------------------------------------------ record

    def start_recording(self, name: str, duration: float = 2.0) -> None:
        self._recording = name
        self._buffer = []
        self._record_until = time.perf_counter() + duration

    def stop_recording(self) -> str | None:
        """Commit the current take immediately.

        The recorder is otherwise purely time-driven, which means there is no way to end
        a take early and no way to test the path deterministically. Both matter: a take
        that never commits is a silent data loss.
        """
        name = self._recording
        self._commit()
        return name

    @property
    def recording(self) -> str | None:
        return self._recording

    @property
    def buffered_frames(self) -> int:
        return len(self._buffer)

    def push(self, vec: np.ndarray) -> None:
        if self._recording is None:
            return
        self._buffer.append(vec)
        if time.perf_counter() >= self._record_until:
            self._commit()

    def _commit(self) -> None:
        name = self._recording
        self._recording = None
        if not name or len(self._buffer) < 4:
            # Too short to be a gesture. Drop it rather than storing noise that would
            # then match everything.
            self._buffer = []
            return
        seq = resample(np.stack(self._buffer), 24)
        g = self.gestures.get(name) or Gesture(name=name)
        g.templates.append(seq)
        del g.templates[:-8]  # keep the 8 most recent takes
        self.gestures[name] = g
        self._buffer = []
        self.save()

    def drop(self, name: str) -> None:
        self.gestures.pop(name, None)
        self.save()

    # ------------------------------------------------------------------ match

    def match(self, seq: np.ndarray) -> dict[str, float]:
        """Similarity 0..1 per gesture (1 = identical). Updates self.scores."""
        if not self.gestures or len(seq) < 4:
            return self.scores
        q = resample(seq, 24)
        out: dict[str, float] = {}
        for name, g in self.gestures.items():
            if not g.templates:
                continue
            # Nearest-template distance: a user's takes vary, and requiring all of
            # them to match would make the gesture brittle.
            best = min(dtw_distance(q, t) for t in g.templates)
            # Map distance → similarity with a soft knee. Distances above ~1.6 are
            # noise; below ~0.25 is a solid match.
            sim = 1.0 / (1.0 + (best / 0.45) ** 2)
            out[name] = float(sim)
        self.scores = out
        return out

    def best(self, seq: np.ndarray) -> tuple[str, float]:
        scores = self.match(seq)
        if not scores:
            return "", 0.0
        name = max(scores, key=scores.__getitem__)
        return name, scores[name]


class GestureTracker:
    """Sliding window of frame vectors + per-gesture firing state.

    Two distinct outputs, deliberately kept apart:

    * **the signal** (`gesture.<name>`) is an *edge*: it is 1.0 for a short pulse when
      the gesture is first recognised, then 0 until you stop performing it. If it were
      the raw similarity, a button mapped to it would retrigger on every frame for as
      long as you held the pose — the "unintended repeated actions" failure this whole
      design exists to prevent.
    * **similarity** (`self.scores`) is the continuous match strength, which the UI
      shows as live feedback and which analog mappings can use directly.
    """

    def __init__(
        self,
        library: GestureLibrary,
        window: float = 1.2,
        hz: float = 30.0,
        pulse: float = 0.12,
    ):
        self.lib = library
        # `window` is in SECONDS and enforced against timestamps. An earlier version
        # sized a deque by `window * hz`, which silently produced a half-length window
        # when the mapper pushed at 60 Hz instead of the assumed 30 — custom gestures
        # then matched against a truncated slice of themselves.
        self.window = window
        self.hz = hz  # kept for callers that still pass it; not used for sizing
        self.pulse = pulse
        self._frames: list[tuple[float, np.ndarray]] = []
        self._hold_until: dict[str, float] = {}
        # Fired gestures stay disarmed until the motion stops matching. Without this,
        # a pose held continuously emits a pulse on every pulse-period — the exact
        # "unintended repeated actions" failure the design is meant to avoid.
        self._disarmed: set[str] = set()
        self.scores: dict[str, float] = {}

    def _prune(self, ts: float) -> None:
        cutoff = ts - self.window
        keep = 0
        for i, (t, _) in enumerate(self._frames):
            if t >= cutoff:
                keep = i
                break
        else:
            keep = len(self._frames)
        if keep:
            del self._frames[:keep]

    def update(self, vec: np.ndarray, ts: float) -> dict[str, float]:
        self._frames.append((ts, vec))
        self._prune(ts)
        self.lib.push(vec)

        seq = np.stack([f for _, f in self._frames]) if len(self._frames) >= 4 else None
        scores = self.lib.match(seq) if seq is not None else {}
        self.scores = scores

        out: dict[str, float] = {}
        for name, score in scores.items():
            g = self.lib.gestures.get(name)
            thr = g.threshold if g else 0.75

            # Re-arm only once the motion has genuinely stopped matching.
            if name in self._disarmed:
                if score < thr * 0.7:
                    self._disarmed.discard(name)
                    self._hold_until.pop(name, None)
                out[name] = 1.0 if self._hold_until.get(name, 0.0) > ts else 0.0
                continue

            if score >= thr:
                self._disarmed.add(name)
                self._hold_until[name] = ts + self.pulse
                out[name] = 1.0
                continue

            out[name] = 0.0
        return out

    def reset(self) -> None:
        self._frames.clear()
        self._hold_until.clear()
        self._disarmed.clear()
        self.scores = {}
