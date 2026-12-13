"""Skeleton + signal overlay drawing on a BGR frame.

Kept separate from Qt so it can also be used headless for debugging (write a PNG).
Drawing is intentionally sparse: the point is to see *your* skeleton, not to admire
MediaPipe's tessellation.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..types import FrameState

# (start, end, colour BGR)
POSE_BONES = (
    (11, 12, (200, 200, 200)),   # shoulders
    (11, 13, (120, 200, 255)),   # L upper arm
    (13, 15, (120, 200, 255)),   # L forearm
    (12, 14, (120, 255, 200)),   # R upper arm
    (14, 16, (120, 255, 200)),   # R forearm
    (11, 23, (170, 170, 170)),   # L torso
    (12, 24, (170, 170, 170)),   # R torso
    (23, 24, (200, 200, 200)),   # hips
    (23, 25, (140, 180, 255)),   # L thigh
    (25, 27, (140, 180, 255)),   # L shin
    (24, 26, (255, 180, 140)),   # R thigh
    (26, 28, (255, 180, 140)),   # R shin
    (27, 31, (140, 180, 255)),   # L foot
    (28, 32, (255, 180, 140)),   # R foot
)

HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

C_BONE = (150, 150, 150)
C_HAND_L = (255, 170, 90)
C_HAND_R = (90, 200, 255)
C_JOINT = (255, 255, 255)


def _pt(norm: np.ndarray, w: int, h: int) -> tuple[int, int]:
    return int(norm[0] * w), int(norm[1] * h)


def draw_skeleton(frame: np.ndarray, state: FrameState, mirror: bool = True) -> np.ndarray:
    out = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = out.shape[:2]
    if state.pose_norm is None:
        return out

    def xy(idx: int) -> tuple[int, int]:
        x, y = _pt(state.pose_norm[idx], w, h)
        return (w - 1 - x, y) if mirror else (x, y)

    for a, b, colour in POSE_BONES:
        cv2.line(out, xy(a), xy(b), colour, 2, cv2.LINE_AA)

    for idx in range(33):
        px, py = xy(idx)
        if 0 <= px < w and 0 <= py < h:
            cv2.circle(out, (px, py), 3, C_JOINT, -1, cv2.LINE_AA)

    for side, hand in state.hands.items():
        colour = C_HAND_L if side == "L" else C_HAND_R
        pts = []
        for lm in hand.norm:
            x, y = _pt(lm, w, h)
            if mirror:
                x = w - 1 - x
            pts.append((x, y))
        for a, b in HAND_BONES:
            cv2.line(out, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for (px, py) in pts:
            cv2.circle(out, (px, py), 2, colour, -1, cv2.LINE_AA)

    return out


def draw_hud(frame: np.ndarray, lines: list[str], origin=(10, 24), colour=(60, 220, 130)) -> None:
    for i, text in enumerate(lines):
        y = origin[1] + i * 20
        cv2.putText(frame, text, (origin[0] + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (origin[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
