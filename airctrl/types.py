"""Shared data types passed between threads."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# MediaPipe pose landmark indices (33-point model)
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

# Hand landmark indices (21-point model)
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP = 12, 10, 9
RING_TIP, RING_PIP, RING_MCP = 16, 14, 13
PINKY_TIP, PINKY_PIP, PINKY_MCP = 20, 18, 17
WRIST = 0

FINGER_CHAINS = (
    (INDEX_TIP, INDEX_PIP, INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
    (RING_TIP, RING_PIP, RING_MCP),
    (PINKY_TIP, PINKY_PIP, PINKY_MCP),
)


@dataclass(slots=True)
class Hand:
    """One detected hand."""

    side: str  # "L" | "R"
    score: float
    norm: np.ndarray  # (21, 3) image-normalised x,y,z
    world: np.ndarray  # (21, 3) metric, wrist-relative


@dataclass(slots=True)
class FrameState:
    """Everything the rest of the pipeline needs about one instant."""

    ts: float = field(default_factory=time.perf_counter)
    pose_norm: np.ndarray | None = None  # (33, 3)
    pose_world: np.ndarray | None = None  # (33, 3) metres, hip-centred
    pose_vis: np.ndarray | None = None  # (33,) per-landmark visibility, 0..1
    pose_score: float = 0.0
    hands: dict[str, Hand] = field(default_factory=dict)
    frame: np.ndarray | None = None  # BGR image for display
    infer_ms: float = 0.0
    fps: float = 0.0
    seq: int = 0

    def has_pose(self) -> bool:
        return self.pose_norm is not None and self.pose_score > 0.4

    def visible(self, idx: int, threshold: float = 0.5) -> bool:
        """Is this landmark actually in frame?

        Per-landmark visibility matters: MediaPipe still emits coordinates for a joint
        it cannot see, guessing at the frame edge. Treating those as real is how
        "walking" silently never works because the ankles were never on screen.
        """
        if self.pose_vis is None or idx >= len(self.pose_vis):
            return self.pose_norm is not None
        return bool(self.pose_vis[idx] >= threshold)

    def hand(self, side: str) -> Hand | None:
        return self.hands.get(side)


@dataclass(slots=True)
class VirtualPad:
    """Snapshot of what we are telling Windows the pad looks like."""

    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: set[str] = field(default_factory=set)

    def as_dict(self) -> dict[str, float]:
        return {
            "pad.left_x": self.left_x,
            "pad.left_y": self.left_y,
            "pad.right_x": self.right_x,
            "pad.right_y": self.right_y,
            "pad.lt": self.lt,
            "pad.rt": self.rt,
        }
