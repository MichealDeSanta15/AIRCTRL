"""Diagnose why motion control is or is not working on *this* machine.

Built because "it doesn't work" is not a bug report anyone can act on. This measures
every signal over a few seconds of you moving (or not moving) and says, per signal,
which of the three real failure modes applies:

  * **stuck**      — has a large non-zero value while it should rest at zero. This is
                     what makes a camera rotate on its own.
  * **dead**       — never changes. Mapped to a button, it can never fire; mapped to an
                     axis, it does nothing. Usually the body part is not visible.
  * **noisy**      — changes a lot but has no usable drift-free rest value.

It also reports what the camera can actually see, because the most common cause of
"walking doesn't work" is that the camera cannot see your legs at all.

Usage:
    python -m airctrl --diagnose            # 15 seconds, follow the prompts
    python -m airctrl --diagnose 30
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import numpy as np

# Signals worth reporting, with the resting value and swing we expect from a person
# standing still and moving normally. Used to classify, not to gate anything.
WATCHED: list[tuple[str, str, float, float]] = [
    # name, label, expected rest magnitude, expected movement when active
    ("body.lean.x", "lean left/right", 0.12, 0.15),
    ("body.lean.z", "lean fwd/back", 0.20, 0.12),
    ("body.stance", "stance width", 0.15, 0.10),
    ("body.crouch", "crouch", 0.10, 0.20),
    ("body.jump", "jump impulse", 0.08, 0.30),
    ("body.cadence", "step/bob pace", 0.10, 0.60),
    ("body.step_cadence", "footfall pace", 0.10, 0.60),
    ("body.bob_cadence", "torso bob pace", 0.10, 0.60),
    ("body.speed", "walk speed", 0.05, 0.20),
    ("hand.L.grip", "left grip", 0.20, 0.30),
    ("hand.R.grip", "right grip", 0.20, 0.30),
    ("hand.L.pinch", "left pinch", 0.20, 0.30),
    ("hand.R.pinch", "right pinch", 0.20, 0.30),
    ("hand.L.pos.x", "left hand x", 0.20, 0.15),
    ("hand.R.pos.x", "right hand x", 0.20, 0.15),
    ("hand.R.pos.y", "right hand y", 0.20, 0.15),
    ("hand.R.aim.yaw", "right aim yaw", 0.25, 0.15),
    ("motion.punch.L", "left punch", 0.05, 0.30),
    ("motion.punch.R", "right punch", 0.05, 0.30),
    ("prop.wheel.angle", "wheel angle", 0.10, 0.20),
]


@dataclass
class SignalStats:
    name: str
    label: str
    rest_expected: float
    move_expected: float
    samples: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.samples)) if self.samples else 0.0

    @property
    def lo(self) -> float:
        return float(np.min(self.samples)) if self.samples else 0.0

    @property
    def hi(self) -> float:
        return float(np.max(self.samples)) if self.samples else 0.0

    @property
    def span(self) -> float:
        return self.hi - self.lo

    @property
    def abs_mean(self) -> float:
        return abs(self.mean)

    def verdict(self, legs_visible: bool) -> tuple[str, str]:
        """Returns (severity, explanation) where severity is ok/warn/bad/none."""
        if not self.samples:
            return "none", "never observed"

        # A signal that is permanently far from zero while it should rest at zero.
        if self.abs_mean > self.rest_expected and self.span < self.move_expected * 0.6:
            return "bad", (
                f"stuck at {self.mean:+.2f} and barely moves. Mapped to a stick this "
                f"drives it permanently (this is what spins a camera). Auto-centering "
                f"should cancel it; if not, avoid this signal."
            )

        if self.span < 0.02:
            if self.name == "body.step_cadence" and not legs_visible:
                return "warn", "no footfalls — expected, the camera cannot see your legs"
            return "warn", "never changes. Mapped to a button it can never fire."

        if self.abs_mean > self.rest_expected * 2:
            return "warn", (
                f"rests well off zero ({self.mean:+.2f}). Fine as a centred stick axis, "
                f"never use it as a trigger."
            )

        return "ok", f"rests near zero, moves {self.span:.2f}"


class Diagnosis:
    def __init__(self, seconds: float = 15.0):
        self.seconds = seconds
        self.stats: dict[str, SignalStats] = {
            name: SignalStats(name, label, rest, move)
            for name, label, rest, move in WATCHED
        }
        self.pose_frames = 0
        self.total_frames = 0
        self.hands_frames = 0
        self.leg_frames = 0
        self.pose_scores: list[float] = []
        self.infer_ms: list[float] = []

    def observe(self, snap) -> None:
        self.total_frames += 1
        feats = snap.feats
        for name, stat in self.stats.items():
            if name in snap.signals:
                stat.samples.append(float(snap.signals[name]))
            elif name in feats:
                stat.samples.append(float(feats[name]))

        state = snap.state
        if state is not None:
            if state.has_pose():
                self.pose_frames += 1
                self.pose_scores.append(state.pose_score)
            if state.hands:
                self.hands_frames += 1
            if state.visible(27) and state.visible(28) and state.visible(25):
                self.leg_frames += 1
            if state.infer_ms > 0:
                self.infer_ms.append(state.infer_ms)

    # ------------------------------------------------------------------ report

    def report(self) -> int:
        total = max(1, self.total_frames)
        pose_pct = 100 * self.pose_frames // total
        hands_pct = 100 * self.hands_frames // total
        legs_pct = 100 * self.leg_frames // total
        legs_visible = legs_pct >= 50

        print()
        print("=" * 78)
        print("WHAT THE CAMERA SEES")
        print("=" * 78)
        print(f"  body detected          {pose_pct:3d}% of frames", end="")
        if self.pose_scores:
            print(f"   (confidence {np.mean(self.pose_scores):.2f})")
        else:
            print("   <-- the camera cannot see a person")
        print(f"  hands detected         {hands_pct:3d}% of frames")
        print(f"  legs in frame          {legs_pct:3d}% of frames", end="")
        if legs_pct < 50:
            print("   <-- walking-in-place CANNOT work from footsteps")
            print("      it will fall back to torso bob; lean-based walking is the")
            print("      reliable option at this distance")
        else:
            print("   ok")
        if self.infer_ms:
            print(f"  inference              {np.median(self.infer_ms):.0f} ms median")

        print()
        print("=" * 78)
        print("SIGNALS")
        print("=" * 78)
        bad: list[str] = []
        warn: list[str] = []
        for name, stat in self.stats.items():
            severity, why = stat.verdict(legs_visible)
            if severity == "none":
                continue
            mark = {"ok": "ok  ", "warn": "WARN", "bad": "BAD "}[severity]
            print(f"  [{mark}] {stat.label:<18} mean {stat.mean:+.2f}  range "
                  f"{stat.lo:+.2f}..{stat.hi:+.2f}  {why}")
            if severity == "bad":
                bad.append(name)
            elif severity == "warn":
                warn.append(name)

        print()
        print("=" * 78)
        print("VERDICT")
        print("=" * 78)
        if pose_pct < 60:
            print("  The camera is not tracking you reliably. Fix this first: stand back")
            print("  so your whole body is in frame and face a light source.")
        if bad:
            print(f"  {len(bad)} signal(s) are stuck and would drive an axis permanently:")
            print(f"    {', '.join(bad)}")
            print("  Auto-centering should cancel these. If a camera axis still drifts,")
            print("  press Recenter in the app while standing still.")
        if not bad and pose_pct >= 60:
            print("  No stuck signals. Movement-style control should work from here.")
        if legs_pct < 50:
            print("  Legs are not visible, so use the Desk profile: it walks from torso")
            print("  lean and hand position instead of footsteps.")
        print()
        return 1 if (bad or pose_pct < 60) else 0


def run(seconds: float = 15.0, profile: str = "default", camera: int = 0) -> int:
    """Live diagnosis. Start, move around when prompted, read the report."""
    from .engine import Engine, EngineConfig
    from .mapping import Profile
    from .paths import profiles_dir

    print()
    print("=" * 78)
    print("AIRCTRL DIAGNOSTIC")
    print("=" * 78)
    print(f"  Running for {seconds:.0f} seconds. It will time your movement in phases:")
    print()
    print("    1. STAND STILL and relax, arms down.        (neutral pose)")
    print("    2. LEAN left and right a few times.")
    print("    3. RAISE your right hand and move it around.")
    print("    4. CLENCH and open both fists.")
    print("    5. If the camera can see your legs, walk in place briefly.")
    print()
    print("  Nothing is sent to a game during this.")
    with contextlib.suppress(EOFError, OSError):
        input("  Press Enter when ready...")

    engine = Engine(
        EngineConfig(camera_index=camera, data_dir=_scratch_data_dir(), backend="null"),
        Profile.load(profiles_dir() / f"{profile}.yaml"),
    )
    engine.start()
    engine.resume()

    diag = Diagnosis(seconds)

    # Warm up: models allocate on first frames and would otherwise dominate the numbers.
    print("\n  warming up models...", flush=True)
    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline:
        engine.snapshot()
        time.sleep(0.05)

    print("  measuring. Follow the phases above.\n", flush=True)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        snap = engine.snapshot()
        diag.observe(snap)
        elapsed = time.perf_counter() - t0
        phase = min(4, int(elapsed / (seconds / 5)))
        hint = [
            "STAND STILL, arms down",
            "LEAN left / right",
            "RAISE right hand, move it",
            "CLENCH and open fists",
            "walk in place (if legs visible)",
        ][phase]
        pct = int(100 * elapsed / seconds)
        print(f"\r  [{pct:3d}%]  {hint:<32}", end="", flush=True)
        time.sleep(0.05)

    print("\r  measuring complete." + " " * 40)
    engine.stop()
    return diag.report()


def _scratch_data_dir():
    """Diagnostics must not touch the user's saved calibration or gestures."""
    import tempfile
    from pathlib import Path

    path = Path(tempfile.gettempdir()) / "airctrl_diagnose"
    path.mkdir(parents=True, exist_ok=True)
    return path
