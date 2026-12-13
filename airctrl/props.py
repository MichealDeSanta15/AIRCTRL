"""Virtual props: imaginary objects with actual physics.

A naive "imaginary steering wheel" is `angle = atan2(right.wrist - left.wrist)`, which
is unusable: it flips when hands cross, explodes when tracking drops, and snaps back
to zero the moment you let go.

Here a prop is a small stateful object:
  * it only *engages* when both grip signals pass a threshold (grab onset)
  * it holds a relative reference frame from the moment of grabbing, so you can hold
    the wheel at any natural angle
  * it integrates towards the observed angle with a spring-damper, giving momentum
  * on release it returns to centre over `return_ms`, not instantly

That last point is what makes a racing game feel like a wheel instead of a switch.
"""
from __future__ import annotations

import math

import numpy as np

from .types import INDEX_MCP, L_WRIST, R_WRIST, WRIST

# --------------------------------------------------------------------------- wheel


class SteeringWheel:
    """Two-hand virtual wheel with relative-angle tracking and spring return."""

    def __init__(
        self,
        engage_grip: float = 0.55,
        release_grip: float = 0.35,
        range_deg: float = 180.0,
        return_ms: float = 420.0,
        stiffness: float = 26.0,
        damping: float = 9.0,
        min_span: float = 0.06,
    ):
        self.engage_grip = engage_grip
        self.release_grip = release_grip
        self.range_rad = math.radians(range_deg) * 0.5
        self.return_tau = return_ms / 1000.0
        self.k = stiffness
        self.c = damping
        self.min_span = min_span

        self.engaged = False
        self.angle = 0.0  # normalised -1..1
        self.angular_vel = 0.0
        self._ref = 0.0
        self._raw = 0.0

    def _observed_angle(self, left: np.ndarray, right: np.ndarray) -> float | None:
        # The wheel is held facing the camera, so turning it moves the hands up and down
        # and the angle lives in the x-y plane. Span is measured in that same plane —
        # an earlier version measured span in x-z, which meant the "hands too close"
        # guard could disagree with the angle it was guarding.
        dx = float(right[0] - left[0])
        dy = float(right[1] - left[1])
        if math.hypot(dx, dy) < self.min_span:
            return None  # hands too close: the angle is meaningless
        return math.atan2(dy, dx)

    def update(
        self,
        left_wrist: np.ndarray | None,
        right_wrist: np.ndarray | None,
        left_grip: float,
        right_grip: float,
        dt: float,
    ) -> float:
        grip_ok = min(left_grip, right_grip) >= self.engage_grip
        grip_lost = min(left_grip, right_grip) <= self.release_grip
        have_hands = left_wrist is not None and right_wrist is not None

        if not self.engaged and grip_ok and have_hands:
            obs = self._observed_angle(left_wrist, right_wrist)
            if obs is not None:
                self.engaged = True
                self._ref = obs
                self.angular_vel = 0.0

        if self.engaged:
            if grip_lost or not have_hands:
                self.engaged = False
            else:
                obs = self._observed_angle(left_wrist, right_wrist)
                if obs is not None:
                    delta = obs - self._ref
                    # unwrap so crossing ±pi doesn't jerk the wheel
                    while delta > math.pi:
                        delta -= 2 * math.pi
                    while delta < -math.pi:
                        delta += 2 * math.pi
                    self._raw = self._clamp(delta / self.range_rad)
                    # spring-damper toward the observed angle
                    accel = self.k * (self._raw - self.angle) - self.c * self.angular_vel
                    self.angular_vel += accel * dt
                    self.angle += self.angular_vel * dt

        if not self.engaged:
            # exponential decay back to centre, keeping momentum for a beat
            self.angular_vel += (0.0 - self.angle) * self.k * dt * 0.6
            self.angular_vel *= max(0.0, 1.0 - self.c * dt)
            self.angle += self.angular_vel * dt
            if abs(self.angle) < 1e-3 and abs(self.angular_vel) < 1e-3:
                self.angle = 0.0
                self.angular_vel = 0.0

        self.angle = self._clamp(self.angle)
        return self.angle

    @staticmethod
    def _clamp(v: float) -> float:
        return -1.0 if v < -1.0 else 1.0 if v > 1.0 else v


# --------------------------------------------------------------------------- sword


class Sword:
    """One-hand swinging prop: tracks orientation and gives angular velocity.

    Output is (angle, speed): angle drives a horizontal attack axis, speed is what a
    "slash" button thresholds on. Speed is the *angular* rate of the blade direction,
    not the wrist's linear speed, so a wrist flick and a full swing are distinguishable
    — which is the whole point of holding a sword rather than pressing a button.
    """

    def __init__(self, engage_grip: float = 0.55, blade_m: float = 0.9):
        self.engage_grip = engage_grip
        self.blade_m = blade_m
        self.engaged = False
        self.angle = 0.0
        self.speed = 0.0
        self._prev_angle: float | None = None

    def update(
        self,
        wrist: np.ndarray | None,
        grip: float,
        direction: np.ndarray | None,
        dt: float,
    ) -> tuple[float, float]:
        if wrist is None or grip < self.engage_grip:
            self.engaged = False
            self.speed *= max(0.0, 1.0 - 8.0 * dt)
            self._prev_angle = None
            return self.angle, self.speed

        self.engaged = True
        if direction is not None:
            a = math.atan2(float(direction[1]), float(direction[0]))
            if self._prev_angle is not None and dt > 0:
                d = a - self._prev_angle
                while d > math.pi:
                    d -= 2 * math.pi
                while d < -math.pi:
                    d += 2 * math.pi
                self.speed = abs(d) / dt
            self.angle = max(-1.0, min(1.0, -a / math.pi))
            self._prev_angle = a
        return self.angle, self.speed


# --------------------------------------------------------------------------- gun


class Gun:
    """Aim + trigger state machine for the finger-gun gesture.

    The trigger tracks *thumb travel after the gesture settled*, not absolute thumb
    curl, so a naturally bent thumb never holds the trigger. Includes a re-arm
    requirement: you must release past `rearm` before the next shot.
    """

    def __init__(self, fire_threshold: float = 0.55, rearm: float = 0.25):
        self.fire_threshold = fire_threshold
        self.rearm = rearm
        self.armed = True
        self.shots = 0
        self.yaw = 0.0
        self.pitch = 0.0

    def update(self, trigger: float, yaw: float, pitch: float) -> bool:
        self.yaw = yaw
        self.pitch = pitch
        if trigger >= self.fire_threshold and self.armed:
            self.armed = False
            self.shots += 1
            return True
        if trigger <= self.rearm:
            self.armed = True
        return False


# --------------------------------------------------------------------------- prop bus


class PropEngine:
    """Owns the props and exposes their outputs as signals."""

    def __init__(self) -> None:
        self.wheel = SteeringWheel()
        self.sword_l = Sword()
        self.sword_r = Sword()
        self.gun_l = Gun()
        self.gun_r = Gun()

    def update(self, fs, sig: dict[str, float], dt: float) -> dict[str, float]:
        """`fs` is a FrameState; `sig` is the current signal snapshot."""
        out: dict[str, float] = {}

        lw = fs.pose_world[L_WRIST].copy() if fs.pose_world is not None else None
        rw = fs.pose_world[R_WRIST].copy() if fs.pose_world is not None else None
        lg = sig.get("hand.L.grip", 0.0)
        rg = sig.get("hand.R.grip", 0.0)

        out["prop.wheel.angle"] = self.wheel.update(lw, rw, lg, rg, dt)
        out["prop.wheel.engaged"] = 1.0 if self.wheel.engaged else 0.0

        for side, obj in (("L", self.sword_l), ("R", self.sword_r)):
            hand = fs.hands.get(side)
            wrist = hand.world[WRIST] if hand is not None else None
            direction = None
            if hand is not None:
                # Blade direction = wrist → index MCP, i.e. the line of the gripped hilt.
                d = hand.world[INDEX_MCP] - hand.world[WRIST]
                n = float(np.linalg.norm(d))
                direction = d / n if n > 1e-6 else None
            angle, speed = obj.update(wrist, sig.get(f"hand.{side}.grip", 0.0), direction, dt)
            out[f"prop.sword.{side}.angle"] = angle
            out[f"prop.sword.{side}.speed"] = min(12.0, speed) / 12.0

        for side, gun in (("L", self.gun_l), ("R", self.gun_r)):
            fired = gun.update(
                sig.get(f"hand.{side}.trigger", 0.0),
                sig.get(f"hand.{side}.aim.yaw", 0.0),
                sig.get(f"hand.{side}.aim.pitch", 0.0),
            )
            out[f"prop.gun.{side}.fired"] = 1.0 if fired else 0.0
            out[f"prop.gun.{side}.yaw"] = gun.yaw
            out[f"prop.gun.{side}.pitch"] = gun.pitch
        return out
