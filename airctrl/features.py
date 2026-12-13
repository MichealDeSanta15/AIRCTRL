"""Feature extraction: raw landmarks → interpretable physical quantities.

Coordinate strategy (important):
  * MediaPipe *world* landmarks are centred on the hips, so hip translation is always
    ~0. Anything that is "the body moving through space" (jump, crouch, bounce) must
    therefore be measured in **normalised image space**, divided by shoulder width so
    it stays scale-invariant when the player steps closer or further from the camera.
  * Anything that is "a limb relative to the body" (lean, arm extension, wrist speed,
    stance) uses **world** landmarks, which are already body-relative metres.

Getting this wrong is the classic source of motion apps that only work at one
distance from the webcam.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .types import (
    FINGER_CHAINS,
    INDEX_MCP,
    INDEX_TIP,
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    MIDDLE_MCP,
    PINKY_MCP,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    FrameState,
    Hand,
)


def _v(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return b - a


def _norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def _unit(x: np.ndarray) -> np.ndarray:
    n = _norm(x)
    return x / n if n > 1e-8 else np.zeros_like(x)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    ua, ub = _unit(a), _unit(b)
    c = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return math.degrees(math.acos(c))


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# --------------------------------------------------------------------------- hands


def finger_flexion(hand: Hand) -> np.ndarray:
    """Per-finger flexion 0 (straight) .. 1 (curled) for index, middle, ring, pinky.

    Geometry: when a finger is straight, the MCP→PIP and PIP→TIP segments point the same
    way (angle ≈ 0°). When it curls, the tip folds back toward the palm (angle → 180°).
    So flexion is the *angle itself*, normalised — not its complement. Getting this
    backwards silently swaps "open hand" and "closed fist" everywhere, which is why the
    test asserts both directions.
    """
    out = np.zeros(4, dtype=np.float32)
    for i, (tip, pip, mcp) in enumerate(FINGER_CHAINS):
        a = _v(hand.world[mcp], hand.world[pip])
        b = _v(hand.world[pip], hand.world[tip])
        if _norm(a) < 1e-8 or _norm(b) < 1e-8:
            continue
        out[i] = clamp(angle_between(a, b) / 165.0, 0.0, 1.0)
    return out


def thumb_flexion(hand: Hand) -> float:
    a = _v(hand.world[THUMB_MCP], hand.world[THUMB_IP])
    b = _v(hand.world[THUMB_IP], hand.world[THUMB_TIP])
    if _norm(a) < 1e-8 or _norm(b) < 1e-8:
        return 0.0
    return clamp(angle_between(a, b) / 165.0, 0.0, 1.0)


def pinch_ratio(hand: Hand) -> float:
    palm = _norm(_v(hand.world[WRIST], hand.world[MIDDLE_MCP]))
    if palm < 1e-8:
        return 1.0
    return _norm(_v(hand.world[THUMB_TIP], hand.world[INDEX_TIP])) / palm


def palm_normal(hand: Hand) -> np.ndarray:
    n = np.cross(
        _v(hand.world[WRIST], hand.world[INDEX_MCP]),
        _v(hand.world[WRIST], hand.world[PINKY_MCP]),
    )
    return _unit(n)


def hand_pose(hand: Hand) -> str:
    """Static hand configuration. Order matters: pinch before fist (pinch curls index)."""
    flex = finger_flexion(hand)
    idx, mid, ring, pinky = float(flex[0]), float(flex[1]), float(flex[2]), float(flex[3])
    thumb = thumb_flexion(hand)

    def ext(v: float) -> bool:
        return v < 0.35

    def cur(v: float) -> bool:
        return v > 0.7

    if pinch_ratio(hand) < 0.30 and idx < 0.72:
        return "pinch"
    if cur(idx) and cur(mid) and cur(ring) and cur(pinky):
        return "fist"
    if ext(idx) and cur(mid) and cur(ring) and cur(pinky):
        return "gun" if thumb < 0.5 else "point"
    if ext(idx) and ext(mid) and ext(ring) and ext(pinky):
        return "open"
    if ext(idx) and ext(mid) and cur(ring) and cur(pinky):
        return "two"
    if ext(idx) and ext(mid) and ext(ring) and cur(pinky):
        return "three"
    return "partial"


# --------------------------------------------------------------------------- steps


class StepDetector:
    """Single-foot step detector with hysteresis.

    A step is a rise-then-fall of foot height above its resting level. Two details make
    this reliable:

      * the resting level is a **rolling minimum** over ~1.5 s, not an EMA — an EMA
        gets dragged upward while the foot is lifted and then misses the next step;
      * rise/fall use *separate* thresholds, so a foot hovering at the threshold can't
        emit thirty steps a second.
    """

    __slots__ = ("_floor", "_up", "events", "fall", "last_t", "min_history", "rise")

    def __init__(self, rise: float = 0.18, fall: float = 0.07, history: int = 45):
        self.rise = rise
        self.fall = fall
        self.min_history = history
        self.events: deque[float] = deque(maxlen=64)
        self.last_t = 0.0
        self._up = False
        self._floor: deque[float] = deque(maxlen=history)

    def update(self, height: float, ts: float) -> bool:
        self._floor.append(height)
        baseline = min(self._floor)
        h = height - baseline

        stepped = False
        if not self._up and h > self.rise:
            self._up = True
            stepped = True
            self.events.append(ts)
            self.last_t = ts
        elif self._up and h < self.fall:
            self._up = False
        return stepped

    def rate(self, ts: float, window: float = 2.0) -> float:
        while self.events and ts - self.events[0] > window:
            self.events.popleft()
        if len(self.events) < 2:
            return 0.0
        span = max(self.events[-1] - self.events[0], ts - self.events[0], 0.25)
        return len(self.events) / min(window, max(span, 0.25))


class Oscillator:
    """Counts cycles of a roughly periodic signal using a rolling median + hysteresis.

    This is what makes locomotion work *without legs*. The torso bobs about once per step
    whether you run in place or sit and bounce, so measuring that gives an analog speed
    to people whose ankles the camera cannot see — which, sitting at a desk, is everyone.

    Amplitude-based rather than FFT-based on purpose: it has to respond within one step,
    not within a two-second analysis window.
    """

    __slots__ = ("_buf", "_state", "band", "events", "history")

    def __init__(self, band: float = 0.10, history: int = 90):
        self.band = band
        self.history = history
        self.events: deque[float] = deque(maxlen=64)
        self._state = 0
        self._buf: deque[float] = deque(maxlen=history)

    def update(self, value: float, ts: float) -> bool:
        self._buf.append(value)
        ordered = sorted(self._buf)
        median = ordered[len(ordered) // 2]
        dev = value - median

        fired = False
        if self._state <= 0 and dev > self.band:
            self._state = 1
            self.events.append(ts)
            fired = True
        elif self._state >= 0 and dev < -self.band:
            self._state = -1
        return fired

    def rate(self, ts: float, window: float = 2.0) -> float:
        while self.events and ts - self.events[0] > window:
            self.events.popleft()
        if len(self.events) < 2:
            return 0.0
        span = max(self.events[-1] - self.events[0], ts - self.events[0], 0.25)
        return len(self.events) / min(window, max(span, 0.25))


class _Ema1:
    __slots__ = ("a", "v")

    def __init__(self, a: float):
        self.a = a
        self.v: float | None = None

    def __call__(self, x: float) -> float:
        self.v = x if self.v is None else self.a * x + (1 - self.a) * self.v
        return self.v


# ------------------------------------------------------------------ feature builder


class FeatureBuilder:
    """Turns a FrameState into a flat dict of physical features (no smoothing choices)."""

    def __init__(self, history_seconds: float = 2.0, hz: float = 30.0):
        n = max(8, int(history_seconds * hz))
        self._ts: deque[float] = deque(maxlen=n)
        self._wrist: dict[str, deque[np.ndarray]] = {
            "L": deque(maxlen=n),
            "R": deque(maxlen=n),
        }
        self._hip_base: _Ema1 | None = None
        self._sh_norm_base = _Ema1(0.05)
        self._step_l = StepDetector()
        self._step_r = StepDetector()
        # Band is in shoulder-width units. Tuned so a ~2 cm torso bob registers (a real
        # seated rock, or running in place at desk distance) while MediaPipe's hip
        # jitter, roughly 3 mm, does not.
        self._bob = Oscillator(band=0.035, history=90)
        self._cadence = _Ema1(0.15)
        self._hip_rise_prev: float | None = None
        self._hip_rise_vel = 0.0
        self._roll_prev: dict[str, float] = {}

    # ---------------------------------------------------------------- body

    def _body(self, fs: FrameState) -> dict[str, float]:
        f: dict[str, float] = {}
        if fs.pose_world is None or fs.pose_norm is None:
            return f
        w, p = fs.pose_world, fs.pose_norm

        shoulder_w = max(0.12, _norm(_v(w[L_SHOULDER], w[R_SHOULDER])))
        f["body.shoulder_width"] = shoulder_w
        sh_mid = (w[L_SHOULDER] + w[R_SHOULDER]) * 0.5
        hip_mid = (w[L_HIP] + w[R_HIP]) * 0.5

        # Lean: shoulder offset over hips in shoulder-width units.
        lean = sh_mid - hip_mid
        f["body.lean.x"] = clamp(lean[0] / shoulder_w, -1.5, 1.5)
        f["body.lean.z"] = clamp(lean[2] / shoulder_w, -1.5, 1.5)

        torso = _unit(_v(hip_mid, sh_mid))
        f["body.torso_lean"] = clamp(torso[1], -1.0, 1.0)

        # Vertical body translation in image space, normalised by apparent shoulder width.
        sh_norm = abs(float(p[L_SHOULDER][0]) - float(p[R_SHOULDER][0]))
        sh_norm = max(0.02, self._sh_norm_base(sh_norm))
        hip_y = (float(p[L_HIP][1]) + float(p[R_HIP][1])) * 0.5
        if self._hip_base is None:
            self._hip_base = _Ema1(0.02)
            self._hip_base(hip_y)
        rise = (self._hip_base(hip_y) - hip_y) / sh_norm  # + = higher than baseline
        f["body.hip_rise"] = clamp(rise, -2.0, 2.0)

        if self._hip_rise_prev is not None and len(self._ts) >= 2:
            dt = max(1e-3, self._ts[-1] - self._ts[-2])
            self._hip_rise_vel = (rise - self._hip_rise_prev) / dt
        self._hip_rise_prev = rise
        f["body.hip_rise_vel"] = clamp(self._hip_rise_vel, -15.0, 15.0)

        # Per-foot height above hips, same normalisation → step detection.
        for side, ankle in (("L", L_ANKLE), ("R", R_ANKLE)):
            h = (hip_y - float(p[ankle][1])) / sh_norm
            det = self._step_l if side == "L" else self._step_r
            det.update(h, fs.ts)
            f[f"body.{side}.foot_height"] = h

        step_cadence = self._step_l.rate(fs.ts) + self._step_r.rate(fs.ts)

        # Torso bob: works with no legs in frame at all. Sat at a desk, "running in
        # place" is not visible to the camera, so requiring ankles means walking can
        # never work. Bob is hip height in image space, normalised by apparent shoulder
        # width so it survives a change of distance. The Oscillator subtracts its own
        # rolling median internally.
        bob_raw = (float(p[L_HIP][1]) + float(p[R_HIP][1])) * 0.5
        self._bob.update(bob_raw / sh_norm, fs.ts)
        bob_cadence = self._bob.rate(fs.ts)

        legs_visible = fs.visible(L_ANKLE) and fs.visible(R_ANKLE) and fs.visible(L_KNEE)
        f["body.legs"] = 1.0 if legs_visible else 0.0

        # Prefer real footfalls when the camera can see the feet; otherwise fall back to
        # the torso bob so locomotion still works seated.
        cadence = step_cadence if legs_visible else bob_cadence
        f["body.step_cadence"] = step_cadence
        f["body.bob_cadence"] = bob_cadence
        f["body.cadence"] = clamp(self._cadence(cadence), 0.0, 8.0)

        # Hand position relative to the torso, in shoulder widths.
        #
        # This is the signal to use for "point where to look": unlike raw hand direction
        # it is not affected by which way your fingers happen to point, it is stable,
        # and it needs no legs. Its neutral point is wherever your hand rests.
        for side, wrist_idx in (("L", L_WRIST), ("R", R_WRIST)):
            if fs.visible(wrist_idx):
                off = w[wrist_idx] - sh_mid
                f[f"hand.{side}.pos.x"] = clamp(float(off[0]) / shoulder_w, -1.5, 1.5)
                f[f"hand.{side}.pos.y"] = clamp(float(off[1]) / shoulder_w, -1.5, 1.5)
            f[f"hand.{side}.visible"] = 1.0 if fs.visible(wrist_idx) else 0.0

        ankle_span = _norm(_v(w[L_ANKLE], w[R_ANKLE]))
        f["body.stance"] = clamp(ankle_span / shoulder_w - 1.0, -1.0, 2.0)

        # Knee bend, 0 straight .. 1 deep squat.
        bends = []
        for hip, knee, ankle in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
            a, b = _v(w[knee], w[hip]), _v(w[knee], w[ankle])
            if _norm(a) > 1e-6 and _norm(b) > 1e-6:
                bends.append(180.0 - angle_between(a, b))
        if bends:
            f["body.knee_bend"] = clamp(float(np.mean(bends)) / 90.0, 0.0, 1.0)
            if len(bends) == 2:
                f["body.knee_asym"] = abs(bends[0] - bends[1]) / 90.0

        # Arm extension and wrist speed (world metres/s).
        for side, sh, el, wr in (
            ("L", L_SHOULDER, L_ELBOW, L_WRIST),
            ("R", R_SHOULDER, R_ELBOW, R_WRIST),
        ):
            a, b = _v(w[el], w[sh]), _v(w[el], w[wr])
            if _norm(a) > 1e-6 and _norm(b) > 1e-6:
                f[f"body.{side}.arm_ext"] = clamp((180.0 - angle_between(a, b)) / 160.0, 0.0, 1.0)

        n = min(len(self._ts), 10)
        if n >= 2:
            dt = self._ts[-1] - self._ts[-n]
            if dt > 1e-4:
                for side in ("L", "R"):
                    buf = self._wrist[side]
                    if len(buf) >= n:
                        v = (buf[-1] - buf[-n]) / dt
                        f[f"body.{side}.wrist_speed"] = clamp(_norm(v), 0.0, 12.0)
                        f[f"body.{side}.wrist_vz"] = clamp(float(v[2]), -12.0, 12.0)
                        f[f"body.{side}.wrist_vy"] = clamp(float(v[1]), -12.0, 12.0)
        return f

    # ---------------------------------------------------------------- hand

    def _hand(self, hand: Hand) -> dict[str, float]:
        f: dict[str, float] = {}
        s = hand.side
        flex = finger_flexion(hand)
        for name, val in zip(("index", "middle", "ring", "pinky"), flex, strict=True):
            f[f"hand.{s}.{name}"] = float(val)
        f[f"hand.{s}.thumb"] = thumb_flexion(hand)
        f[f"hand.{s}.pinch"] = clamp(1.0 - pinch_ratio(hand) / 0.45, 0.0, 1.0)
        f[f"hand.{s}.grip"] = float(np.clip(flex.mean(), 0.0, 1.0))

        n = palm_normal(hand)
        f[f"hand.{s}.normal_x"], f[f"hand.{s}.normal_y"], f[f"hand.{s}.normal_z"] = (
            float(n[0]),
            float(n[1]),
            float(n[2]),
        )

        d = _unit(_v(hand.world[INDEX_MCP], hand.world[INDEX_TIP]))
        f[f"hand.{s}.aim_x"], f[f"hand.{s}.aim_y"], f[f"hand.{s}.aim_z"] = (
            float(d[0]),
            float(d[1]),
            float(d[2]),
        )

        roll = math.atan2(n[1], n[0])
        prev = self._roll_prev.get(s)
        f[f"hand.{s}.roll"] = roll
        f[f"hand.{s}.roll_speed"] = 0.0 if prev is None else clamp((roll - prev) * 12.0, -3.0, 3.0)
        self._roll_prev[s] = roll

        f[f"hand.{s}.palm_size"] = max(
            1e-3, _norm(_v(hand.world[WRIST], hand.world[MIDDLE_MCP]))
        )
        f[f"hand.{s}.pose_id"] = float(
            {"fist": 0, "open": 1, "point": 2, "gun": 3, "pinch": 4, "two": 5, "three": 6, "partial": 7}[
                hand_pose(hand)
            ]
        )
        return f

    # ---------------------------------------------------------------- public

    def build(self, fs: FrameState) -> dict[str, float]:
        feats: dict[str, float] = {}
        feats.update(self._body(fs))
        for hand in fs.hands.values():
            feats.update(self._hand(hand))

        self._ts.append(fs.ts)
        if fs.pose_world is not None:
            for side, idx in (("L", L_WRIST), ("R", R_WRIST)):
                self._wrist[side].append(fs.pose_world[idx].copy())
        return feats
