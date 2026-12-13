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

from .types import FINGER_CHAINS, INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST, Hand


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
    def from_json(cls, raw: dict) -> "Gesture":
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

    @property
    def recording(self) -> str | None:
        return self._recording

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
    """Sliding window of frame vectors + per-gesture fire state with cooldown.

    Fires once per performance: after a match, the gesture must fall below
    `reset_below` before it can fire again. Without that, a held pose emits events
    at the frame rate.
    """

    def __init__(self, library: GestureLibrary, window: float = 1.2, hz: float = 30.0):
        self.lib = library
        self.window = window
        self.maxlen = int(window * hz)
        self._frames: list[tuple[float, np.ndarray]] = []
        self._fired: set[str] = set()

    def update(self, vec: np.ndarray, ts: float) -> dict[str, float]:
        self._frames.append((ts, vec))
        del self._frames[:-self.maxlen]
        self.lib.push(vec)

        seq = np.stack([f for _, f in self._frames]) if len(self._frames) >= 4 else None
        scores = self.lib.match(seq) if seq is not None else {}

        out: dict[str, float] = {}
        for name, score in scores.items():
            g = self.lib.gestures.get(name)
            thr = g.threshold if g else 0.9
            if score >= thr and name not in self._fired:
                self._fired.add(name)
                out[name] = score
            elif score < thr * 0.7:
                self._fired.discard(name)
            out.setdefault(name, 0.0)
        # Expose continuous similarity too, for UI feedback and analog use.
        for name, score in scores.items():
            out[name] = max(out.get(name, 0.0), score if name in self._fired else 0.0)
        return out

    def reset(self) -> None:
        self._frames.clear()
        self._fired.clear()
