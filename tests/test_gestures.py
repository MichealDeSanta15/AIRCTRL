"""Tests for the few-shot gesture pipeline.

The promise is "perform a movement three times and it works". These tests check the
parts that make that promise true rather than approximately true:

* recording a take actually stores a template
* the same motion recognised against itself scores high
* a *different* motion does not fire
* a gesture fires once per performance, not once per frame
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.gestures import (
    Gesture,
    GestureLibrary,
    GestureTracker,
    dtw_distance,
    frame_vector,
    hand_vector,
    resample,
)
from airctrl.types import Hand

# --------------------------------------------------------------------- fixtures


def moving_hand(side: str, phase: float) -> Hand:
    """A hand whose fingers open and close with `phase` — a simple, recognisable motion."""
    w = np.zeros((21, 3), dtype=np.float32)
    curl = 0.5 + 0.5 * np.sin(phase)  # 0 = open, 1 = closed
    w[0] = (0.0, 0.0, 0.0)
    chain = {5: -0.03, 9: -0.01, 13: 0.01, 17: 0.03}
    for mcp, x in chain.items():
        w[mcp] = (x, 0.08, 0.0)
        w[mcp + 1] = (x, 0.11, 0.0)
        w[mcp + 2] = (x, 0.11 - curl * 0.04, curl * 0.02)
        w[mcp + 3] = (x, 0.08 - curl * 0.06, curl * 0.03)
    w[1] = (0.03, 0.015, 0.0)
    w[2] = (0.045, 0.03, 0.0)
    w[3] = (0.06, 0.045, 0.0)
    w[4] = (0.075, 0.06, 0.0)
    return Hand(side=side, score=0.95, norm=w.copy(), world=w)


def sequence(kind: str, n: int = 24, side: str = "R") -> np.ndarray:
    """Build a 137-dim frame sequence for one of two distinct motions."""
    frames = []
    for i in range(n):
        t = i / (n - 1)
        if kind == "wave":
            hand = moving_hand(side, t * 4 * np.pi)
            feats = {"body.lean.x": 0.4 * np.sin(t * 2 * np.pi)}
        elif kind == "punch":
            hand = moving_hand(side, 0.0)
            # A sharp extension then retraction, in a different body channel.
            feats = {"body.R.wrist_speed": 6.0 if 0.3 < t < 0.6 else 0.5}
        else:
            hand = moving_hand(side, 0.0)
            feats = {}
        frames.append(frame_vector(feats, {side: hand}))
    return np.stack(frames)


# --------------------------------------------------------------------- tests


def test_hand_vector_is_pose_invariant_to_translation():
    """The same hand shape at a different position must produce the same descriptor,
    or a gesture only works in the spot you recorded it."""
    a = moving_hand("R", 1.0)
    b = moving_hand("R", 1.0)
    b.world = b.world + np.array([0.5, -0.3, 0.2], dtype=np.float32)
    va, vb = hand_vector(a), hand_vector(b)
    assert np.allclose(va, vb, atol=1e-5), "translation leaked into the hand descriptor"


def test_hand_vector_is_scale_invariant():
    """Hand size (and camera distance) must not change the descriptor."""
    a = moving_hand("R", 1.0)
    b = moving_hand("R", 1.0)
    b.world = b.world * 1.6
    va, vb = hand_vector(a), hand_vector(b)
    assert np.allclose(va, vb, atol=1e-4), "scale leaked into the hand descriptor"


def test_resample_handles_edge_cases():
    assert resample(np.zeros((0, 4)), 5).shape == (5, 1)
    assert resample(np.ones((1, 4)), 5).shape == (5, 4)
    assert resample(np.random.rand(30, 4), 12).shape == (12, 4)


def test_recording_stores_a_template(tmp_path: Path):
    lib = GestureLibrary(tmp_path / "g.json")
    seq = sequence("wave")
    lib.start_recording("wave", duration=60.0)
    for row in seq:
            lib.push(row)
    assert lib.buffered_frames == 24, "every pushed frame should be buffered"
    lib.stop_recording()
    assert "wave" in lib.gestures
    assert len(lib.gestures["wave"].templates) == 1


def test_recording_persists_to_disk(tmp_path: Path):
    path = tmp_path / "g.json"
    lib = GestureLibrary(path)
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()
    assert path.exists()

    reloaded = GestureLibrary(path)
    assert "wave" in reloaded.gestures
    assert len(reloaded.gestures["wave"].templates) == 1


def test_same_gesture_scores_high_and_different_scores_low(tmp_path: Path):
    lib = GestureLibrary(tmp_path / "g.json")
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()

    scores = lib.match(sequence("wave"))
    assert scores["wave"] > 0.7, f"self-match should be strong, got {scores['wave']}"

    other = lib.match(sequence("punch"))
    assert other["wave"] < 0.5, f"an unrelated motion should not match, got {other['wave']}"


def test_three_takes_improve_robustness(tmp_path: Path):
    """Nearest-template matching means a sloppy take should not break recognition."""
    lib = GestureLibrary(tmp_path / "g.json")
    rng = np.random.default_rng(3)
    for _ in range(3):
        lib.start_recording("wave", duration=60.0)
        noisy = sequence("wave") + rng.normal(scale=0.05, size=(24, 137)).astype(np.float32)
        for row in noisy:
            lib.push(row)
        lib.stop_recording()
    assert len(lib.gestures["wave"].templates) == 3
    # A clean performance should still match, because we take the nearest template.
    assert lib.match(sequence("wave"))["wave"] > 0.7


def test_tracker_fires_once_per_performance(tmp_path: Path):
    """A continuously-matching motion must produce ONE rising edge, not one per frame.

    Counting rising edges rather than high frames matters: the signal is a short pulse by
    design, so a 60 Hz mapper cannot miss it. Counting the pulse's own frames would look
    like repeated firing when it is in fact a single event.
    """
    lib = GestureLibrary(tmp_path / "g.json")
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()

    tracker = GestureTracker(lib)
    seq = sequence("wave")
    edges = 0
    high_frames = 0
    prev = 0.0
    t = 0.0
    for i in range(60):
        value = tracker.update(seq[i % len(seq)], t).get("wave", 0.0)
        if value > 0.0:
            high_frames += 1
        if value > 0.0 and prev == 0.0:
            edges += 1
        prev = value
        t += 1 / 30

    assert edges == 1, f"a held gesture must fire exactly once, fired {edges} times"
    # And the pulse must outlast a single frame, or a 60 Hz mapper can miss it.
    assert high_frames >= 2, "the pulse is too short for a 60 Hz mapper to observe"


def test_gesture_window_is_measured_in_time_not_frames(tmp_path: Path):
    """The mapping loop pushes frames at 60 Hz, not the 30 Hz the tracker assumed.

    A count-based window therefore held only half the intended duration, and a gesture
    was matched against a truncated slice of itself — which reads as "custom gestures
    are flaky" rather than as a bug. The window must prune by timestamp.
    """
    lib = GestureLibrary(tmp_path / "g.json")
    tracker = GestureTracker(lib, window=1.2)

    # Push 2 seconds of frames at 60 Hz.
    t = 0.0
    for _ in range(120):
        tracker.update(np.zeros(137, dtype=np.float32), t)
        t += 1 / 60

    span = tracker._frames[-1][0] - tracker._frames[0][0]
    assert 1.1 <= span <= 1.3, f"window should hold ~1.2 s of frames, held {span:.2f} s"


def test_gesture_window_is_stable_across_frame_rates(tmp_path: Path):
    lib = GestureLibrary(tmp_path / "g.json")
    for hz in (15, 30, 60, 90):
        tracker = GestureTracker(lib, window=1.0)
        t = 0.0
        for _ in range(hz * 3):  # three seconds at this rate
            tracker.update(np.zeros(137, dtype=np.float32), t)
            t += 1 / hz
        span = tracker._frames[-1][0] - tracker._frames[0][0]
        assert 0.9 <= span <= 1.1, f"at {hz} Hz the window held {span:.2f} s"
    """The mapping thread ticks at 60 Hz and buttons trigger on edges, so the pulse has
    to span more than one mapper frame even though tracking runs at 30 Hz."""
    lib = GestureLibrary(tmp_path / "g.json")
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()

    tracker = GestureTracker(lib, pulse=0.12)
    seq = sequence("wave")
    t = 0.0
    mapper_observed = 0
    mapper_seen_edge = False
    prev = 0.0
    for i in range(40):
        value = tracker.update(seq[i % len(seq)], t).get("wave", 0.0)
        for _ in range(2):  # mapper ticks twice per tracked frame
            if value > 0.0:
                mapper_observed += 1
            if value > 0.0 and prev == 0.0 and not mapper_seen_edge:
                mapper_seen_edge = True
            prev = value
        t += 1 / 30
    assert mapper_observed >= 2
    assert mapper_seen_edge, "the mapper never saw a rising edge"


def test_tracker_rearms_after_the_gesture_is_dropped(tmp_path: Path):
    lib = GestureLibrary(tmp_path / "g.json")
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()

    tracker = GestureTracker(lib)
    idle = np.zeros(137, dtype=np.float32)

    # Perform it.
    t = 0.0
    for row in sequence("wave"):
        tracker.update(row, t)
        t += 1 / 30
    assert tracker._hold_until.get("wave", 0.0) > 0, "gesture should have fired"

    # Return to rest; the window must roll over so the next performance can fire.
    for _ in range(60):
        tracker.update(idle, t)
        t += 1 / 30
    assert tracker._hold_until.get("wave", 0.0) == 0.0, "tracker never re-armed after the gesture ended"


def test_empty_library_matches_nothing(tmp_path: Path):
    lib = GestureLibrary(tmp_path / "g.json")
    assert lib.match(sequence("wave")) == {}
    assert lib.best(sequence("wave")) == ("", 0.0)


def test_dropping_a_gesture_updates_disk(tmp_path: Path):
    path = tmp_path / "g.json"
    lib = GestureLibrary(path)
    lib.start_recording("wave", duration=60.0)
    for row in sequence("wave"):
            lib.push(row)
    lib.stop_recording()
    lib.drop("wave")
    assert "wave" not in lib.gestures
    assert "wave" not in GestureLibrary(path).gestures


def test_corrupt_library_file_does_not_crash(tmp_path: Path):
    path = tmp_path / "g.json"
    path.write_text("{not json at all", encoding="utf-8")
    lib = GestureLibrary(path)
    assert lib.gestures == {}


def test_short_recording_is_rejected(tmp_path: Path):
    """A 1-frame take is noise and must not become a matchable gesture."""
    lib = GestureLibrary(tmp_path / "g.json")
    lib.start_recording("junk", duration=60.0)
    lib.push(np.zeros(137, dtype=np.float32))
    lib.stop_recording()
    assert "junk" not in lib.gestures, "a 1-frame take should not be stored"


def test_template_count_is_bounded(tmp_path: Path):
    """Templates are kept to the 8 most recent takes so the file cannot grow forever."""
    lib = GestureLibrary(tmp_path / "g.json")
    for _ in range(12):
        lib.start_recording("wave", duration=60.0)
        for row in sequence("wave"):
            lib.push(row)
        lib.stop_recording()
    assert len(lib.gestures["wave"].templates) <= 8


def test_dtw_handles_length_difference():
    """Durations vary between performances; DTW must not punish that."""
    short = sequence("wave", 16)
    long = sequence("wave", 40)
    assert dtw_distance(short, long) < dtw_distance(short, sequence("punch", 40))


def test_gesture_round_trips_through_json():
    g = Gesture(name="x", threshold=0.8, templates=[np.random.rand(24, 137).astype(np.float32)])
    restored = Gesture.from_json(g.to_json())
    assert restored.name == "x"
    assert restored.threshold == 0.8
    assert len(restored.templates) == 1
    assert np.allclose(restored.templates[0], g.templates[0], atol=1e-5)
