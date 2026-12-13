"""Headless smoke test: synthetic landmarks through the whole pipeline.

Runs without a camera, a game or a driver. This is the test that must pass before any
UI work is trusted, because it exercises the exact path a real frame takes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.features import FeatureBuilder
from airctrl.filters import OneEuro
from airctrl.mapping import MappingRuntime, Profile
from airctrl.signals import SignalBus, SignalEngine
from airctrl.types import FrameState, Hand

PROFILES = Path(__file__).resolve().parent.parent / "profiles"


# --------------------------------------------------------------------------- fixtures


def make_hand(side: str = "R", open_fingers: bool = True) -> Hand:
    """A synthetic hand.

    Anatomy modelled: a *straight* finger has collinear MCP→PIP→TIP joints, so the
    flexion angle between the two segments is ~0°. A *curled* finger folds the tip back
    toward the palm, driving that angle toward 180°. The fixture mirrors this exactly,
    because if it didn't, the tests would happily pass while the live app inverted
    open and closed hands.
    """
    w = np.zeros((21, 3), dtype=np.float32)
    w[0] = (0.0, 0.0, 0.0)  # wrist

    chain = {
        "index": (5, 6, 7, 8, -0.030),
        "middle": (9, 10, 11, 12, -0.010),
        "ring": (13, 14, 15, 16, 0.010),
        "pinky": (17, 18, 19, 20, 0.030),
    }
    for _name, (mcp, pip, dip, tip, x) in chain.items():
        w[mcp] = (x, 0.080, 0.0)
        if open_fingers:
            # Collinear segments: straight line along +y.
            w[pip] = (x, 0.110, 0.0)
            w[dip] = (x, 0.135, 0.0)
            w[tip] = (x, 0.160, 0.0)
        else:
            # Curl: PIP continues up, then DIP/TIP fold back down over the palm.
            w[pip] = (x, 0.110, 0.0)
            w[dip] = (x, 0.095, 0.020)
            w[tip] = (x, 0.070, 0.030)

    # Thumb, also collinear when extended.
    w[1] = (0.030, 0.015, 0.0)
    w[2] = (0.045, 0.030, 0.0)
    w[3] = (0.060, 0.045, 0.0)
    if open_fingers:
        w[4] = (0.075, 0.060, 0.0)
    else:
        w[4] = (0.050, 0.055, 0.035)  # folded across the palm

    return Hand(side=side, score=0.95, norm=w.copy(), world=w)


def make_pose(lean: float = 0.0, hip_rise: float = 0.0, knee_bend: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic standing pose. `lean` shifts shoulders, `hip_rise` lifts the body."""
    sw = 0.35
    norm = np.zeros((33, 3), dtype=np.float32)
    world = np.zeros((33, 3), dtype=np.float32)
    for i in range(33):
        norm[i] = (0.5, 0.5, 0.0)
    shoulder_y = 0.35 - hip_rise * 0.06
    hip_y = 0.62 - hip_rise * 0.06

    norm[11] = (0.5 - sw / 2 + lean * 0.1, shoulder_y, 0.0)
    norm[12] = (0.5 + sw / 2 + lean * 0.1, shoulder_y, 0.0)
    norm[23] = (0.5 - sw / 2, hip_y, 0.0)
    norm[24] = (0.5 + sw / 2, hip_y, 0.0)
    norm[13] = (0.5 - sw / 2 - 0.03, (shoulder_y + hip_y) / 2, 0.0)
    norm[14] = (0.5 + sw / 2 + 0.03, (shoulder_y + hip_y) / 2, 0.0)
    norm[15] = (0.5 - sw / 2 - 0.03, hip_y, 0.0)
    norm[16] = (0.5 + sw / 2 + 0.03, hip_y, 0.0)
    knee_y = (hip_y + 0.9) / 2 + knee_bend * 0.05
    norm[25] = (0.5 - sw / 2, knee_y, 0.0)
    norm[26] = (0.5 + sw / 2, knee_y, 0.0)
    norm[27] = (0.5 - sw / 2, 0.9, 0.0)
    norm[28] = (0.5 + sw / 2, 0.9, 0.0)
    norm[31] = (0.5 - sw / 2, 0.93, 0.0)
    norm[32] = (0.5 + sw / 2, 0.93, 0.0)
    norm[0] = (0.5 + lean * 0.12, 0.18, 0.0)

    # World coords: metres, hip-centred. Reuse the same layout in metres.
    world[11] = (-sw / 2 + lean * 0.1, 0.5, 0.0)
    world[12] = (sw / 2 + lean * 0.1, 0.5, 0.0)
    world[23] = (-sw / 2, 0.0, 0.0)
    world[24] = (sw / 2, 0.0, 0.0)
    world[13] = (-sw / 2, 0.25, 0.0)
    world[14] = (sw / 2, 0.25, 0.0)
    world[15] = (-sw / 2, 0.0, 0.0)
    world[16] = (sw / 2, 0.0, 0.0)
    world[25] = (-sw / 2, -0.45, 0.0 - knee_bend * 0.1)
    world[26] = (sw / 2, -0.45, 0.0 - knee_bend * 0.1)
    world[27] = (-sw / 2, -0.9, 0.0)
    world[28] = (sw / 2, -0.9, 0.0)
    return norm, world


def frame(lean=0.0, hip_rise=0.0, knee_bend=0.0, hands=("L", "R"), open_hands=True, ts=0.0) -> FrameState:
    norm, world = make_pose(lean, hip_rise, knee_bend)
    fs = FrameState(ts=ts, pose_norm=norm, pose_world=world, pose_score=0.9)
    for side in hands:
        fs.hands[side] = make_hand(side, open_hands)
    return fs


# --------------------------------------------------------------------------- tests


def test_one_euro_smooths_and_is_stable():
    f = OneEuro(1.0, 0.1, 1.0)
    t = 0.0
    for _ in range(30):
        out = f(1.0, t)
        t += 1 / 60
    assert abs(out - 1.0) < 0.05, "filter should converge to a constant input"
    assert abs(f.velocity) < 0.2, "velocity should settle near zero"


def test_one_euro_tracks_fast_motion():
    """A fast but real movement must not be flattened.

    Note the input: a *ramp*, not a one-frame ±1 square wave. A 1-frame alternation is
    indistinguishable from noise, and smoothing it to zero is the correct behaviour —
    asserting otherwise would force us to ship a filter that jitters.
    """
    f = OneEuro(1.0, 0.5, 1.0)
    t = 0.0
    out = 0.0
    for i in range(20):
        out = f(i / 19.0, t)  # 0 → 1 over ~330 ms
        t += 1 / 60
    assert out > 0.7, f"filter should follow a fast ramp, got {out}"
    assert f.velocity > 1.0, "velocity estimate should register the fast motion"


def test_features_produce_lean():
    fb = FeatureBuilder()
    fs = frame(lean=1.0)
    feats = fb.build(fs)
    assert feats["body.lean.x"] > 0.1


def test_features_hand_open_vs_fist():
    fb = FeatureBuilder()
    feats_open = fb.build(frame(open_hands=True))
    fb2 = FeatureBuilder()
    feats_fist = fb2.build(frame(open_hands=False))
    assert feats_open["hand.R.grip"] < 0.35
    assert feats_fist["hand.R.grip"] > 0.5


def test_signal_engine_publishes_catalogue():
    bus = SignalBus()
    eng = SignalEngine(bus)
    fb = FeatureBuilder()
    for i in range(10):
        fs = frame(open_hands=True, ts=i / 30)
        eng.update(fs, fb.build(fs))
    for name in (
        "body.lean.x", "body.crouch", "body.jump", "body.speed", "body.cadence",
        "hand.L.grip", "hand.R.grip", "hand.R.pinch", "hand.R.trigger",
        "motion.punch.L", "motion.punch.R",
    ):
        assert name in bus.values, f"missing signal {name}"


def test_profile_loads_and_compiles():
    for path in PROFILES.glob("*.yaml"):
        prof = Profile.load(path)
        assert not prof.validate(), f"{path.name}: {prof.validate()}"
        assert prof.axes or prof.buttons, f"{path.name} maps nothing"


def test_mapping_axis_output_range():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.left_x", "from": "sig", "deadzone": 0.1, "curve": 1.5}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    for value in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        pad = rt.tick({"sig": value}, 1 / 60)
        assert -1.001 <= pad.left_x <= 1.001, f"{value} → {pad.left_x}"


def test_mapping_button_cooldown():
    prof = Profile.from_dict({
        "name": "t",
        "buttons": [{"target": "pad.a", "from": "sig", "when": "> 0.5", "hold_ms": 50, "cooldown_ms": 200}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    presses = 0
    prev = 0.0
    for _i in range(60):  # 1 second of a solid hold
        pad = rt.tick({"sig": 1.0}, 1 / 60)
        if "pad.a" in pad.buttons and prev == 0.0:
            presses += 1
        prev = 1.0 if "pad.a" in pad.buttons else 0.0
    assert presses == 1, f"a held signal should fire once per cooldown, got {presses}"


def test_mapping_button_latch():
    prof = Profile.from_dict({
        "name": "t",
        "buttons": [{"target": "pad.lb", "from": "sig", "when": "> 0.5", "latch": True}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    rt.tick({"sig": 1.0}, 1 / 60)
    held = rt.tick({"sig": 0.0}, 1 / 60)
    assert "pad.lb" in held.buttons, "latch should hold after the source drops"


def test_mode_enters_and_exits():
    prof = Profile.from_dict({
        "name": "t",
        "modes": [{
            "name": "aim", "enter": "hand.R.is_gun > 0.5", "exit": "hand.R.is_gun < 0.5",
            "axes": [{"target": "pad.right_x", "from": "aim"}],
        }],
    }).compile()
    rt = MappingRuntime(prof, 60)
    rt.tick({"hand.R.is_gun": 1.0, "aim": 0.8}, 1 / 60)
    assert "aim" in rt.active_modes
    pad = rt.tick({"hand.R.is_gun": 1.0, "aim": 0.8}, 1 / 60)
    assert pad.right_x > 0.5
    rt.tick({"hand.R.is_gun": 0.0, "aim": 0.0}, 1 / 60)
    assert "aim" not in rt.active_modes


def test_trigger_axis_is_unipolar():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.rt", "from": "sig"}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    assert rt.tick({"sig": -1.0}, 1 / 60).rt == pytest.approx(0.0, abs=1e-3)
    assert rt.tick({"sig": 1.0}, 1 / 60).rt == pytest.approx(1.0, abs=1e-3)


def test_lean_full_drives_stick():
    """End-to-end: after the neutral pose is learned, a strong lean moves the stick.

    Note the two phases. The first ~1.5 s defines the neutral pose, during which the
    axis deliberately outputs zero. Leaning during that window would define the lean
    itself as neutral — which is correct behaviour, not a bug: whatever you are doing
    when capture runs becomes "zero".
    """
    prof = Profile.load(PROFILES / "desk.yaml")
    rt = MappingRuntime(prof, 60)
    bus = SignalBus()
    eng = SignalEngine(bus)
    fb = FeatureBuilder()

    # Phase 1: stand neutral so the axis learns where zero is.
    for i in range(150):  # 2.5 s at 60 Hz
        fs = frame(lean=0.0, open_hands=True, ts=i / 60)
        pad = rt.tick(eng.update(fs, fb.build(fs)).snapshot(), 1 / 60)
    assert pad.left_x == 0.0, "a neutral pose must produce a centred stick"

    # Phase 2: lean hard. The synthetic pose is deliberately sub-maximal (a real body
    # produces a larger shoulder-over-hip offset), so this asserts "clearly moved and in
    # the right direction" rather than a specific magnitude.
    for i in range(150, 400):
        fs = frame(lean=1.0, open_hands=True, ts=i / 60)
        pad = rt.tick(eng.update(fs, fb.build(fs)).snapshot(), 1 / 60)
    assert pad.left_x > 0.25, f"lean should drive left_x, got {pad.left_x}"

    # Direction check: leaning the other way must reverse it.
    for i in range(400, 650):
        fs = frame(lean=-1.0, open_hands=True, ts=i / 60)
        pad = rt.tick(eng.update(fs, fb.build(fs)).snapshot(), 1 / 60)
    assert pad.left_x < -0.25, f"opposite lean should reverse the axis, got {pad.left_x}"


def test_stick_y_convention_end_to_end():
    """Documents the y-axis convention, because it is a double negation and easy to break.

    ``VirtualPad.y`` is *positive means stick down* (screen convention). ``ViGEmBackend``
    negates it on the way out, because XInput is positive-up. The net effect is what a
    player feels, so assert that rather than the intermediate number:

        raise your hand -> camera looks up
        speed up        -> move forward
    """
    from airctrl.input_backend import _to_i16
    from airctrl.mapping import MappingRuntime, Profile

    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.right_y", "from": "hand.R.pos.y", "invert_source": True}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    for _ in range(120):
        rt.tick({"hand.R.pos.y": 0.0}, 1 / 60)
    for _ in range(60):
        pad = rt.tick({"hand.R.pos.y": 0.6}, 1 / 60)

    assert pad.right_y < 0, "raising the hand must produce a negative pad value"
    # …which the backend negates into a positive XInput value, i.e. stick up.
    xinput_y = _to_i16(-pad.right_y)
    assert xinput_y > 0, "the game must see stick-up when the hand is raised"


def test_axis_is_dead_until_neutral_is_learned():
    """Guards against the original bug: a biased signal must not move a stick while the
    neutral estimate is still warming up, or a camera spins on startup."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.right_x", "from": "body.lean.z"}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    for _ in range(30):  # 0.5 s: well inside the capture window
        pad = rt.tick({"body.lean.z": 0.4}, 1 / 60)
        assert pad.right_x == 0.0, "a biased signal moved an axis before capture finished"


def test_biased_source_is_cancelled_after_capture():
    """The specific Silent Hill bug: depth bias spun the camera permanently."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.right_x", "from": "body.lean.z"}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    for _ in range(180):  # 3 s of a *constant biased* signal
        pad = rt.tick({"body.lean.z": 0.35}, 1 / 60)
    assert abs(pad.right_x) < 0.02, f"constant bias should cancel out, got {pad.right_x}"

    # And a real change from that biased rest must still register.
    for _ in range(60):
        pad = rt.tick({"body.lean.z": 0.75}, 1 / 60)
    assert pad.right_x > 0.3, f"a real deviation should still move the axis, got {pad.right_x}"


def test_unipolar_signals_are_never_centred():
    """Centring a speed or a trigger would subtract the very thing being expressed."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [
            {"target": "pad.lt", "from": "body.speed"},
            {"target": "pad.rt", "from": "hand.R.grip"},
        ],
    }).compile()
    rt = MappingRuntime(prof, 60)
    assert not prof.axes[0].centered()
    assert not prof.axes[1].centered()
    for _ in range(180):
        pad = rt.tick({"body.speed": 0.8, "hand.R.grip": 0.9}, 1 / 60)
    assert pad.lt > 0.7, f"speed must not be centred away, got {pad.lt}"
    assert pad.rt > 0.8, f"grip must not be centred away, got {pad.rt}"


def test_recenter_clears_the_learned_neutral():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.left_x", "from": "body.lean.x"}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    for _ in range(180):
        rt.tick({"body.lean.x": 0.3}, 1 / 60)
    assert rt.centering.neutralizer("pad.left_x").neutral == pytest.approx(0.3, abs=0.06)

    rt.recenter()
    # During the new capture the axis is dead again, not passing the old neutral through.
    pad = rt.tick({"body.lean.x": 0.3}, 1 / 60)
    assert pad.left_x == 0.0
    assert rt.centering_active


def test_centre_can_be_overridden_per_axis():
    """A profile must be able to say "no, this one really is absolute"."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.left_x", "from": "body.lean.x", "center": False}],
    }).compile()
    assert not prof.axes[0].centered()
    rt = MappingRuntime(prof, 60)
    for _ in range(30):
        pad = rt.tick({"body.lean.x": 0.5}, 1 / 60)
    assert pad.left_x > 0.3, "an explicitly uncentred axis should pass values through"


def test_wheel_engaged_and_turns():
    from airctrl.props import SteeringWheel

    wheel = SteeringWheel()
    left = np.array([-0.15, 0.0, 0.0])
    right = np.array([0.15, 0.0, 0.0])
    for _ in range(5):
        wheel.update(left, right, 0.9, 0.9, 1 / 60)
    assert wheel.engaged

    # rotate the handle 40 degrees
    th = np.radians(40)
    r2 = np.array([0.3 * np.cos(th), 0.3 * np.sin(th), 0.0])
    l2 = np.array([-0.3 * np.cos(th), -0.3 * np.sin(th), 0.0])
    for _ in range(60):
        angle = wheel.update(l2, r2, 0.9, 0.9, 1 / 60)
    assert angle > 0.25, f"wheel should turn, got {angle}"


def test_wheel_returns_to_centre():
    from airctrl.props import SteeringWheel

    wheel = SteeringWheel(return_ms=100)
    wheel.angle = 0.8
    wheel.engaged = False
    for _ in range(120):
        wheel.update(None, None, 0.0, 0.0, 1 / 60)
    assert abs(wheel.angle) < 0.1, "wheel should spring back"


def test_gun_rearms_only_after_release():
    from airctrl.props import Gun

    gun = Gun(fire_threshold=0.5, rearm=0.2)
    assert gun.update(0.9, 0.0, 0.0) is True
    assert gun.update(0.9, 0.0, 0.0) is False, "held trigger must not autofire"
    gun.update(0.0, 0.0, 0.0)
    assert gun.update(0.9, 0.0, 0.0) is True


def test_step_detector_counts_cadence():
    from airctrl.features import StepDetector

    det = StepDetector()
    t = 0.0
    steps = 0
    for i in range(120):
        h = 0.35 if (i % 20) < 10 else 0.0  # 1 Hz square-ish foot lift
        if det.update(h, t):
            steps += 1
        t += 1 / 30
    assert 3 <= steps <= 8, f"expected ~6 steps in 4 s, got {steps}"


def test_dtw_self_match_is_near_one():
    from airctrl.gestures import dtw_distance

    rng = np.random.default_rng(0)
    seq = rng.normal(size=(20, 8)).astype(np.float32)
    assert dtw_distance(seq, seq) < 0.01


def test_dtw_distinguishes_different_motion():
    from airctrl.gestures import dtw_distance

    rng = np.random.default_rng(0)
    a = np.tile(np.linspace(0, 1, 20)[:, None], (1, 8)).astype(np.float32)
    b = np.tile(np.linspace(1, 0, 20)[:, None], (1, 8)).astype(np.float32)
    far = dtw_distance(a, b)
    near = dtw_distance(a, a + rng.normal(scale=0.01, size=a.shape).astype(np.float32))
    assert far > near * 5


def test_expression_rejects_unsafe_code():
    from airctrl.mapping import CompiledExpr, ProfileError

    for bad in ("__import__('os').system('echo hi')", "open('/etc/passwd')", "1 if 1 else 2"):
        with pytest.raises(ProfileError):
            CompiledExpr(bad)
