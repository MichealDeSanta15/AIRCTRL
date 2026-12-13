"""Tests for the hand-ROI coordinate mapping.

This is the one piece of geometry in the tracker that is entirely my own code, and it
is easy to get subtly wrong: the hand model runs on a *cropped* image, so every landmark
it returns is relative to that crop. If the mapping back to full-frame coordinates is
off, hands are drawn in the wrong place and every hand signal is wrong — while the app
still looks like it is working.

Since hand detection can't be exercised without a real hand in front of a real camera,
these tests drive the mapping function directly with fabricated MediaPipe results.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.tracker import Tracker  # noqa: E402


# --------------------------------------------------------------------- fakes


@dataclass
class _Point:
    x: float
    y: float
    z: float = 0.0


@dataclass
class _Category:
    category_name: str
    score: float


class _Result:
    """Minimal stand-in for MediaPipe's HandLandmarkerResult."""

    def __init__(self, points: list[tuple[float, float]], handedness: str = "Right"):
        self.hand_landmarks = [[_Point(x, y) for x, y in points]]
        self.hand_world_landmarks = [[_Point(x - points[0][0], y - points[0][1], 0.0) for x, y in points]]
        self.handedness = [[_Category(handedness, 0.9)]]


def _points(n: int = 21, base: tuple[float, float] = (0.5, 0.5)) -> list[tuple[float, float]]:
    return [(base[0] + i * 0.001, base[1] + i * 0.001) for i in range(n)]


# --------------------------------------------------------------------- tests


def test_roi_landmarks_map_to_correct_full_frame_position():
    """A hand at the centre of a crop must land at the crop's centre in full frame."""
    frame_w, frame_h = 960, 540
    # Crop: x 200..500 (width 300), y 100..300 (height 200)
    bx0, by0, bw, bh = 200, 100, 300, 200
    res = _Result(_points(base=(0.5, 0.5)))  # dead centre of the crop

    hands = Tracker._hands_from_result(res, (bx0, by0), (bw, bh), (frame_w, frame_h))
    hand = hands["R"]

    # Centre of the crop in full-frame normalised coordinates:
    expected_x = (bx0 + bw * 0.5) / frame_w
    expected_y = (by0 + bh * 0.5) / frame_h

    assert hand.norm[0][0] == pytest.approx(expected_x, abs=1e-5), (
        f"x mapped to {hand.norm[0][0]:.4f}, expected {expected_x:.4f}"
    )
    assert hand.norm[0][1] == pytest.approx(expected_y, abs=1e-5)


def test_roi_mapping_uses_full_frame_not_crop_origin():
    """Regression guard: dividing by the crop edge instead of the frame size.

    An earlier version divided by (offset + size), which is only correct when the crop
    touches the frame edge. Hands then drift further off as the crop moves inward.
    """
    frame_w, frame_h = 960, 540
    bx0, by0, bw, bh = 300, 150, 200, 120  # does NOT touch the right/bottom edge

    res = _Result(_points(base=(1.0, 1.0)))  # bottom-right corner of the crop
    hand = Tracker._hands_from_result(res, (bx0, by0), (bw, bh), (frame_w, frame_h))["R"]

    expected_x = (bx0 + bw) / frame_w
    expected_y = (by0 + bh) / frame_h
    assert hand.norm[0][0] == pytest.approx(expected_x, abs=1e-5)
    assert hand.norm[0][1] == pytest.approx(expected_y, abs=1e-5)
    # And it must land inside the frame.
    assert 0.0 <= hand.norm[0][0] <= 1.0
    assert 0.0 <= hand.norm[0][1] <= 1.0


def test_full_frame_pass_through_is_identity():
    """With a full-frame crop, coordinates must pass through unchanged."""
    frame_w, frame_h = 640, 480
    res = _Result(_points(base=(0.25, 0.75)))
    hands = Tracker._hands_from_result(res, (0, 0), (frame_w, frame_h), (frame_w, frame_h))
    assert hands["R"].norm[0][0] == pytest.approx(0.25, abs=1e-5)
    assert hands["R"].norm[0][1] == pytest.approx(0.75, abs=1e-5)


def test_handedness_is_parsed_to_side():
    assert "L" in Tracker._hands_from_result(_Result(_points(), "Left"), (0, 0), (640, 480), (640, 480))
    assert "R" in Tracker._hands_from_result(_Result(_points(), "Right"), (0, 0), (640, 480), (640, 480))


def test_world_landmarks_are_carried_through():
    res = _Result(_points())
    hands = Tracker._hands_from_result(res, (0, 0), (640, 480), (640, 480))
    assert hands["R"].world.shape == (21, 3)
    assert hands["R"].score == pytest.approx(0.9)


def test_roi_box_covers_head_and_both_arms():
    """The ROI must be generous: hands leave the shoulder box mid-punch."""
    # shoulders at x 0.35/0.65, y 0.30; hips 0.40; wrists at 0.30/0.70, y 0.45
    norm = np.zeros((33, 3), dtype=np.float32)
    for i in range(33):
        norm[i] = (0.5, 0.5, 0.0)
    norm[0] = (0.5, 0.20, 0.0)    # nose
    norm[11] = (0.35, 0.30, 0.0)  # L shoulder
    norm[12] = (0.65, 0.30, 0.0)  # R shoulder
    norm[13] = (0.32, 0.38, 0.0)  # L elbow
    norm[14] = (0.68, 0.38, 0.0)  # R elbow
    norm[15] = (0.30, 0.45, 0.0)  # L wrist
    norm[16] = (0.70, 0.45, 0.0)  # R wrist

    box = Tracker._hand_roi_box(None, norm, 960, 540)  # type: ignore[arg-type]
    assert box is not None
    bx0, by0, bx1, by1 = box

    # Every wrist must be inside the crop, otherwise hands get cut off.
    for x, y in ((0.30, 0.45), (0.70, 0.45)):
        assert bx0 <= x * 960 <= bx1, "left/right edge clips a hand"
        assert by0 <= y * 540 <= by1, "top/bottom edge clips a hand"

    # And there must be real margin for motion between frames.
    assert (bx1 - bx0) > 0.30 * 960
    assert (by1 - by0) > 0.20 * 540


def test_roi_box_rejects_degenerate_pose():
    norm = np.zeros((33, 3), dtype=np.float32)
    for i in range(33):
        norm[i] = (0.5, 0.5, 0.0)
    assert Tracker._hand_roi_box(None, norm, 960, 540) is None  # type: ignore[arg-type]


def test_roi_box_is_clamped_to_frame():
    norm = np.zeros((33, 3), dtype=np.float32)
    for i in range(33):
        norm[i] = (0.5, 0.5, 0.0)
    norm[0] = (0.02, 0.02, 0.0)
    norm[11] = (0.05, 0.05, 0.0)
    norm[12] = (0.95, 0.05, 0.0)
    norm[15] = (0.03, 0.10, 0.0)
    norm[16] = (0.97, 0.10, 0.0)
    box = Tracker._hand_roi_box(None, norm, 960, 540)  # type: ignore[arg-type]
    assert box is not None
    bx0, by0, bx1, by1 = box
    assert bx0 >= 0 and by0 >= 0
    assert bx1 <= 960 and by1 <= 540
