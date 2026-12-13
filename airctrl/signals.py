"""Signal layer: features → named continuous signals with confidence.

This is the architectural heart. Nothing in here knows about games, keys or pads.
It produces numbers in a fixed convention (mostly -1..1 or 0..1) plus a confidence.
Mapping lives elsewhere, so a racing profile and a fighting profile consume the exact
same signals.

Filtering policy per signal is declared, not hardcoded:
  * 'fast'  — One-Euro tuned for snappy response (aiming, punching)
  * 'smooth' — One-Euro tuned for stability (lean, crouch)
  * 'raw'   — no filter (already discrete or rate-limited)
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass

from .calibration import Calibration
from .features import clamp, hand_pose
from .filters import OneEuro
from .types import FrameState

FILTER_PRESETS: dict[str, tuple[float, float, float]] = {
    #      min_cutoff, beta, d_cutoff
    "fast": (3.0, 0.35, 1.2),
    "smooth": (1.0, 0.05, 1.0),
    "aim": (2.2, 0.10, 1.0),
}


@dataclass(slots=True)
class Signal:
    value: float
    conf: float = 1.0
    raw: float = 0.0

    def __float__(self) -> float:
        return self.value


class SignalBus:
    """Holds the latest value of every signal and the filter state that produced it."""

    def __init__(self, calib: Calibration | None = None):
        self.calib = calib or Calibration()
        self.values: dict[str, Signal] = {}
        self._filters: dict[str, OneEuro] = {}

    def set(self, name: str, value: float, conf: float = 1.0, preset: str = "raw") -> float:
        raw = value
        if preset != "raw":
            f = self._filters.get(name)
            if f is None:
                mc, beta, dc = FILTER_PRESETS[preset]
                f = OneEuro(mc, beta, dc)
                self._filters[name] = f
            # One-Euro takes a timestamp; use a monotonic counter in seconds.
            value = f(raw, _clock())
        prev = self.values.get(name)
        self.values[name] = Signal(value, conf, raw)
        return prev.value if prev else value

    def get(self, name: str, default: float = 0.0) -> float:
        s = self.values.get(name)
        return s.value if s else default

    def conf(self, name: str) -> float:
        s = self.values.get(name)
        return s.conf if s else 0.0

    def snapshot(self) -> dict[str, float]:
        return {k: v.value for k, v in self.values.items()}

    def confidences(self) -> dict[str, float]:
        return {k: v.conf for k, v in self.values.items()}

    def reset_filters(self) -> None:
        for f in self._filters.values():
            f.reset()


_T0 = _time.perf_counter()


def _clock() -> float:
    return _time.perf_counter() - _T0


# --------------------------------------------------------------------------- engine


class SignalEngine:
    """Maps features to the public signal catalogue declared in docs/PLAN.md."""

    def __init__(self, bus: SignalBus):
        self.bus = bus
        self._trigger_base: dict[str, float] = {}
        self._pose_hist: dict[str, list[str]] = {"L": [], "R": []}

    # ---------------------------------------------------------------- helpers

    @property
    def calib(self) -> Calibration:
        return self.bus.calib

    def _deadband(self, x: float, dz: float) -> float:
        if abs(x) <= dz:
            return 0.0
        return (x - dz if x > 0 else x + dz) / (1.0 - dz)

    def _stable_pose(self, side: str, pose: str) -> str:
        """Debounce hand pose: require 3 of the last 4 frames to agree."""
        h = self._pose_hist[side]
        h.append(pose)
        del h[:-4]
        if len(h) >= 3 and h.count(h[-1]) >= 3:
            return h[-1]
        return h[-2] if len(h) >= 2 else pose

    # ---------------------------------------------------------------- main

    def update(self, fs: FrameState, feats: dict[str, float]) -> SignalBus:
        c = self.calib
        has_body = fs.pose_world is not None
        body_conf = 1.0 if has_body else 0.0

        # ---- body translation signals
        self.bus.set(
            "body.lean.x",
            clamp(self._deadband(feats.get("body.lean.x", 0.0) / c.lean_full, 0.08), -1, 1),
            body_conf,
            "smooth",
        )
        self.bus.set(
            "body.lean.z",
            clamp(feats.get("body.lean.z", 0.0) / c.lean_full, -1, 1),
            body_conf,
            "smooth",
        )
        self.bus.set(
            "body.lean.y",
            clamp(feats.get("body.torso_lean", 0.0) * 2.0 - 1.0, -1, 1),
            body_conf,
            "smooth",
        )

        knee = feats.get("body.knee_bend", 0.0)
        crouch = clamp((knee - 0.12) / c.crouch_depth, 0.0, 1.0)
        self.bus.set("body.crouch", crouch, body_conf, "smooth")

        hip_vel = feats.get("body.hip_rise_vel", 0.0)
        jump = clamp(hip_vel / c.jump_speed, 0.0, 1.5)
        self.bus.set("body.jump", jump, body_conf, "fast")

        self.bus.set("body.bounce", clamp(abs(hip_vel) / (c.jump_speed * 0.35), 0, 1), body_conf, "fast")

        cadence = feats.get("body.cadence", 0.0)
        speed = clamp((cadence - c.walk_hz * 0.8) / max(0.2, c.sprint_hz - c.walk_hz * 0.8), 0, 1)
        self.bus.set("body.speed", speed, body_conf, "smooth")
        self.bus.set("body.cadence", cadence, body_conf)
        self.bus.set("body.step_cadence", feats.get("body.step_cadence", 0.0), body_conf)
        self.bus.set("body.bob_cadence", feats.get("body.bob_cadence", 0.0), body_conf)
        # Whether the camera can actually see the legs. Drives the fallback from
        # footfall cadence to torso bob, and is surfaced in the UI so "walking doesn't
        # work" has a visible cause instead of being a mystery.
        self.bus.set("body.legs", feats.get("body.legs", 0.0), 1.0)

        self.bus.set("body.stance", clamp(feats.get("body.stance", 0.0), -1, 2), body_conf, "smooth")

        # Arm extension per side. Profiles need this to distinguish "guarding" from
        # "swinging" — a defence stance is a raised, bent arm, which is not the same as
        # a punch even though both are hand movements.
        for side in ("L", "R"):
            ext = feats.get(f"body.{side}.arm_ext", 0.0)
            self.bus.set(f"body.{side}.arm_ext", clamp(ext, 0.0, 1.0), body_conf, "smooth")
            self.bus.set(
                f"body.{side}.wrist_speed",
                clamp(feats.get(f"body.{side}.wrist_speed", 0.0) / max(0.1, c.punch_speed), 0.0, 2.0),
                body_conf,
                "fast",
            )

        # ---- hands
        for side in ("L", "R"):
            # Position relative to the torso. Available even when the hand model misses,
            # because it only needs the wrist from the pose model — which is what makes
            # it the dependable choice for pointing-style camera control.
            self.bus.set(
                f"hand.{side}.pos.x",
                clamp(feats.get(f"hand.{side}.pos.x", 0.0), -1.5, 1.5),
                float(feats.get(f"hand.{side}.visible", 0.0)),
                "smooth",
            )
            self.bus.set(
                f"hand.{side}.pos.y",
                clamp(feats.get(f"hand.{side}.pos.y", 0.0), -1.5, 1.5),
                float(feats.get(f"hand.{side}.visible", 0.0)),
                "smooth",
            )
            if side not in fs.hands:
                self.bus.set(f"hand.{side}.present", 0.0, 0.0)
                continue
            hand = fs.hands[side]
            self.bus.set(f"hand.{side}.present", 1.0, hand.score)

            grip = feats.get(f"hand.{side}.grip", 0.0)
            self.bus.set(f"hand.{side}.grip", grip, hand.score, "smooth")
            self.bus.set(f"hand.{side}.pinch", feats.get(f"hand.{side}.pinch", 0.0), hand.score, "fast")
            self.bus.set(f"hand.{side}.thumb", feats.get(f"hand.{side}.thumb", 0.0), hand.score, "fast")

            pose = self._stable_pose(side, hand_pose(hand))
            pose_val = {
                "fist": 0.0,
                "open": 1.0,
                "point": 2.0,
                "gun": 3.0,
                "pinch": 4.0,
                "two": 5.0,
                "three": 6.0,
                "partial": 7.0,
            }[pose]
            self.bus.set(f"hand.{side}.pose", pose_val, hand.score)
            for name in ("fist", "open", "point", "gun", "pinch", "two", "three"):
                self.bus.set(f"hand.{side}.is_{name}", 1.0 if pose == name else 0.0, hand.score)

            # Trigger: thumb travel *relative to when the gun pose was formed*, so a
            # naturally bent thumb doesn't hold the trigger down forever.
            if pose == "gun":
                base = self._trigger_base.get(side)
                thumb = feats.get(f"hand.{side}.thumb", 0.0)
                if base is None or thumb < base - 0.1:
                    base = thumb
                    self._trigger_base[side] = base
                else:
                    self._trigger_base[side] = base + (thumb - base) * 0.01  # slow drift up
                trigger = clamp((thumb - base - 0.08) / max(0.05, c.trigger_close), 0.0, 1.0)
            else:
                self._trigger_base.pop(side, None)
                trigger = 0.0
            self.bus.set(f"hand.{side}.trigger", trigger, hand.score, "fast")

            self.bus.set(f"hand.{side}.aim.yaw", clamp(feats.get(f"hand.{side}.aim_x", 0.0) * 2, -1, 1), hand.score, "aim")
            self.bus.set(f"hand.{side}.aim.pitch", clamp(-feats.get(f"hand.{side}.aim_y", 0.0) * 2, -1, 1), hand.score, "aim")
            self.bus.set(f"hand.{side}.roll", clamp(feats.get(f"hand.{side}.roll", 0.0) / 3.1416, -1, 1), hand.score, "fast")

        # ---- motion primitives
        for side in ("L", "R"):
            speed = feats.get(f"body.{side}.wrist_speed", 0.0)
            ext = feats.get(f"body.{side}.arm_ext", 0.0)
            fist = self.bus.get(f"hand.{side}.is_fist", 0.0) if f"hand.{side}.present" in self.bus.values else 0.0
            # A punch = fast wrist + arm extending + closed hand. Missing hand tracking
            # shouldn't kill punches, so the fist term is a bonus, not a requirement.
            punch = clamp(
                (speed / c.punch_speed) * 0.62 + (ext / c.punch_reach) * 0.30 + fist * 0.08, 0, 1.5
            )
            self.bus.set(f"motion.punch.{side}", punch, body_conf, "fast")

            vy = feats.get(f"body.{side}.wrist_vy", 0.0)
            swing = clamp((abs(vy) / c.punch_speed) * 0.85, 0, 1.5)
            self.bus.set(f"motion.swing.{side}", swing, body_conf, "fast")

            self.bus.set(f"motion.raise.{side}", clamp((ext - 0.55) / 0.4, 0, 1), body_conf, "smooth")

        return self.bus
