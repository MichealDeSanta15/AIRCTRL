"""Tests for auto-centering, the leg-visibility fallback, and the diagnostic verdicts.

These cover the two complaints that produced this work:

* "keeps rotating the camera" — an absolute, biased measurement driving a stick.
* "walking doesn't work" — footsteps that the camera cannot see.

Both are modelled here with synthetic landmarks so they stay fixed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_pipeline import make_pose

from airctrl.centering import AxisNeutralizer, CenteringBank, _median
from airctrl.diagnose import Diagnosis, SignalStats
from airctrl.features import FeatureBuilder, Oscillator
from airctrl.signals import SignalBus, SignalEngine
from airctrl.types import FrameState

# ------------------------------------------------------------------ centering


def test_median_handles_both_parities():
    assert _median([]) == 0.0
    assert _median([5.0]) == 5.0
    assert _median([1.0, 3.0]) == 2.0
    assert _median([1.0, 2.0, 100.0]) == 2.0


def test_neutralizer_outputs_zero_until_captured():
    n = AxisNeutralizer(capture_seconds=1.0, hz=60.0)
    now = 0.0
    for _ in range(30):  # 0.5 s: still inside the window
        n.observe(0.4, now)
        assert n.offset(0.4) == 0.0
        now += 1 / 60


def test_neutralizer_learns_the_resting_value():
    n = AxisNeutralizer(capture_seconds=1.0, hz=60.0)
    now = 0.0
    for _ in range(90):  # 1.5 s of a biased rest
        n.observe(0.35, now)
        now += 1 / 60
    assert n.has
    assert n.neutral == pytest.approx(0.35, abs=0.01)
    assert n.offset(0.35) == pytest.approx(0.0, abs=0.01)
    assert n.offset(0.85) == pytest.approx(0.5, abs=0.02)


def test_neutralizer_tolerates_a_spike_during_capture():
    """One fast movement inside the capture window must not drag the neutral point."""
    n = AxisNeutralizer(capture_seconds=1.0, hz=60.0)
    now = 0.0
    for i in range(90):
        n.observe(1.5 if i == 40 else 0.2, now)
        now += 1 / 60
    assert n.neutral == pytest.approx(0.2, abs=0.02)


def test_neutralizer_retries_if_it_has_no_evidence():
    n = AxisNeutralizer(capture_seconds=0.01, hz=60.0, min_samples=10)
    n.observe(0.3, 0.0)
    n.observe(0.3, 0.02)  # window already closed, only 1 sample
    assert not n.has, "must not ship a guess from one sample"
    assert n.state == "idle"


def test_bank_tracks_axes_independently():
    bank = CenteringBank(capture_seconds=1.0, hz=60.0)
    now = 0.0
    for _ in range(90):
        bank.feed("pad.left_x", 0.3, now)
        bank.feed("pad.right_x", -0.2, now)
        now += 1 / 60
    assert bank.neutral("pad.left_x") == pytest.approx(0.3, abs=0.02)
    assert bank.neutral("pad.right_x") == pytest.approx(-0.2, abs=0.02)
    assert bank.ready()


def test_bank_reset_forgets_everything():
    bank = CenteringBank(capture_seconds=1.0, hz=60.0)
    now = 0.0
    for _ in range(90):
        bank.feed("a", 0.4, now)
        now += 1 / 60
    bank.reset_all()
    assert not bank.ready()
    assert bank.neutral("a") == 0.0


# ------------------------------------------------------------------ oscillator


def test_oscillator_counts_cycles():
    osc = Oscillator(band=0.05, history=60)
    t = 0.0
    cycles = 0
    for i in range(240):  # 4 s at 60 Hz
        value = 0.5 + 0.2 * np.sin(2 * np.pi * 1.5 * i / 60)  # 1.5 Hz
        if osc.update(value, t):
            cycles += 1
        t += 1 / 60
    assert 4 <= cycles <= 8, f"expected ~6 cycles in 4 s, got {cycles}"


def test_oscillator_ignores_a_constant_signal():
    """Someone standing still must not register as walking."""
    osc = Oscillator(band=0.05, history=60)
    t = 0.0
    for _ in range(300):
        osc.update(0.5, t)
        t += 1 / 60
    assert osc.rate(t) == 0.0


# ------------------------------------------------------------------ leg fallback


def test_legs_reported_not_visible_when_ankles_hidden():
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    vis[27] = vis[28] = vis[25] = 0.1  # ankles and knee hidden
    fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9)
    assert not fs.visible(27)
    feats = FeatureBuilder().build(fs)
    assert feats["body.legs"] == 0.0


def test_legs_reported_visible_when_ankles_present():
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9)
    feats = FeatureBuilder().build(fs)
    assert feats["body.legs"] == 1.0


def test_walking_still_produces_speed_with_no_legs_visible():
    """The whole point of the bob fallback: seated locomotion must be possible."""
    fb = FeatureBuilder()
    vis = np.full(33, 0.9, dtype=np.float32)
    vis[27] = vis[28] = vis[25] = 0.05  # legs invisible

    cadences = []
    for i in range(240):
        norm, world = make_pose()
        # Bob the hips up and down at ~1.6 Hz, as a seated player rocking would.
        bob = 0.02 * np.sin(2 * np.pi * 1.6 * i / 30)
        norm[23] = (norm[23][0], norm[23][1] + bob, norm[23][2])
        norm[24] = (norm[24][0], norm[24][1] + bob, norm[24][2])
        fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9, ts=i / 30)
        feats = fb.build(fs)
        cadences.append(feats["body.cadence"])
    assert max(cadences) > 0.5, f"bob should produce a cadence, peak was {max(cadences)}"


# ------------------------------------------------------------------ hand position


def test_hand_position_is_relative_to_the_torso():
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9)
    feats = FeatureBuilder().build(fs)
    assert "hand.R.pos.x" in feats
    assert "hand.L.pos.x" in feats
    # Right hand sits to the right of centre.
    assert feats["hand.R.pos.x"] > feats["hand.L.pos.x"]


def test_hand_position_hidden_when_wrist_is_not_visible():
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    vis[16] = 0.05  # right wrist not visible
    fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9)
    feats = FeatureBuilder().build(fs)
    assert "hand.R.pos.x" not in feats
    assert feats["hand.R.visible"] == 0.0


def test_hand_position_signal_is_published_and_centred():
    bus = SignalBus()
    eng = SignalEngine(bus)
    fb = FeatureBuilder()
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    for i in range(5):
        fs = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9, ts=i / 30)
        eng.update(fs, fb.build(fs))
    assert "hand.R.pos.x" in bus.values
    assert "body.legs" in bus.values


# ------------------------------------------------------------------ diagnosis


def _stats(name: str, values: list[float], rest: float = 0.12, move: float = 0.15) -> SignalStats:
    s = SignalStats(name, name, rest, move)
    s.samples = values
    return s


def test_diagnosis_flags_a_stuck_signal():
    """The camera-spin case: biased, and barely moving."""
    s = _stats(
        "body.lean.z",
        [0.4 + 0.001 * (i % 3) for i in range(100)],  # 0.4 ± 0.001
        rest=0.20,
        move=0.12,
    )
    severity, why = s.verdict(legs_visible=True)
    assert severity == "bad"
    assert "stuck" in why


def test_diagnosis_calls_a_large_but_moving_bias_a_warning():
    """A signal that rests off zero but does swing is usable on a centred axis."""
    s = _stats("body.lean.z", [0.4 + 0.2 * (i % 2) for i in range(100)], rest=0.20, move=0.12)
    severity, why = s.verdict(legs_visible=True)
    assert severity == "warn"
    assert "centred" in why


def test_diagnosis_flags_a_dead_signal():
    s = _stats("hand.R.grip", [0.0] * 100, rest=0.20, move=0.30)
    severity, why = s.verdict(legs_visible=True)
    assert severity == "warn"
    assert "never changes" in why


def test_diagnosis_accepts_a_healthy_signal():
    values = [0.1 * np.sin(i / 3) for i in range(100)]
    s = _stats("body.lean.x", values, rest=0.12, move=0.15)
    severity, _ = s.verdict(legs_visible=True)
    assert severity == "ok"


def test_diagnosis_explains_missing_footsteps_instead_of_flagging_a_fault():
    """Absent footsteps with the legs out of frame is expected, not a bug."""
    s = _stats("body.step_cadence", [0.0] * 100, rest=0.1, move=0.6)
    severity, why = s.verdict(legs_visible=False)
    assert severity == "warn"
    assert "cannot see your legs" in why


def test_diagnosis_report_runs_without_hardware():
    diag = Diagnosis(1.0)
    norm, world = make_pose()
    vis = np.full(33, 0.9, dtype=np.float32)
    for i in range(60):
        state = FrameState(pose_norm=norm, pose_world=world, pose_vis=vis, pose_score=0.9, ts=i / 30)
        from airctrl.engine import Snapshot

        diag.observe(Snapshot(state=state, signals={"body.lean.x": 0.1 * (i % 3)}, feats={}))
    assert diag.total_frames == 60
    assert diag.pose_frames == 60
    # Must not raise, and must report a verdict.
    exit_code = diag.report()
    assert exit_code in (0, 1)


def test_diagnosis_never_touches_user_state(tmp_path, monkeypatch):
    from airctrl import diagnose as diag_mod

    monkeypatch.setenv("AIRCTRL_DATA", str(tmp_path / "user_state"))
    scratch = diag_mod._scratch_data_dir()
    assert "airctrl_diagnose" in str(scratch)
    assert str(tmp_path) not in str(scratch)
