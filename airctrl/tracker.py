"""MediaPipe Tasks wrapper: pose + hands, with an upper-body ROI for hand detail.

Running the hand model on the full 960x540 frame is wasteful and loses small fingers.
We crop to the torso/head box that the pose model just gave us and run hands there,
which roughly doubles effective finger resolution and cuts hand latency.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .types import FrameState, Hand

_mp_vision = mp.tasks.vision
_mp_img = mp.Image
_mp_format = mp.ImageFormat.SRGB

POSE_LITE = "pose_landmarker_lite.task"
POSE_FULL = "pose_landmarker_full.task"
HANDS = "hand_landmarker.task"


class Tracker:
    def __init__(
        self,
        model_dir: Path,
        pose_model: str = POSE_LITE,
        processes: int = 2,
        hand_roi: bool = True,
        min_hand_conf: float = 0.5,
    ):
        self.model_dir = Path(model_dir)
        self.hand_roi = hand_roi
        self.min_hand_conf = min_hand_conf
        self._last_ts_ms = 0

        pose_path = self.model_dir / pose_model
        hand_path = self.model_dir / HANDS
        for p in (pose_path, hand_path):
            if not p.exists():
                raise FileNotFoundError(f"missing model {p} — run scripts/fetch_models.py")

        pose_opts = _mp_vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        hand_opts = _mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_path)),
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._pose = _mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self._hands = _mp_vision.HandLandmarker.create_from_options(hand_opts)

        self._ema_infer = 0.0
        self._seq = 0
        self._warmup = 3  # first frames include graph allocation; exclude them from stats
        self._next_fallback = 0.0

    # ------------------------------------------------------------------ internals

    def _ts_ms(self, ts: float) -> int:
        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        ms = int(ts * 1000)
        if ms <= self._last_ts_ms:
            ms = self._last_ts_ms + 1
        self._last_ts_ms = ms
        return ms

    def _hand_roi_box(
        self, pose_norm: np.ndarray, w: int, h: int
    ) -> tuple[int, int, int, int] | None:
        """Box covering head + both arms, padded. None if pose is unusable."""
        from .types import L_ELBOW, L_SHOULDER, L_WRIST, NOSE, R_ELBOW, R_SHOULDER, R_WRIST

        pts = pose_norm[[NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST], :2]
        xs, ys = pts[:, 0], pts[:, 1]
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        span_x, span_y = x1 - x0, y1 - y0

        # A collapsed pose (every landmark on top of every other) is not a person we can
        # trust. Without this the padding below produces a confident-looking box around a
        # single pixel, and hand detection then runs on a meaningless crop forever.
        if span_x < 1e-3 and span_y < 1e-3:
            return None

        # Generous padding: hands leave the box mid-punch, and we must not clip them.
        pad_x = max(0.10, span_x * 0.45)
        pad_y = max(0.10, span_y * 0.35)
        x0 = max(0.0, x0 - pad_x)
        x1 = min(1.0, x1 + pad_x)
        y0 = max(0.0, y0 - pad_y)
        y1 = min(1.0, y1 + pad_y)
        bx0, by0 = int(x0 * w), int(y0 * h)
        bx1, by1 = int(x1 * w), int(y1 * h)
        if bx1 - bx0 < 32 or by1 - by0 < 32:
            return None
        return bx0, by0, bx1, by1

    @staticmethod
    def _hands_from_result(
        res, offset: tuple[int, int], size: tuple[int, int], frame_size: tuple[int, int]
    ) -> dict[str, Hand]:
        ox, oy = offset
        bw, bh = size
        fw, fh = frame_size
        out: dict[str, Hand] = {}
        for i, lm_list in enumerate(res.hand_landmarks):
            world = res.hand_world_landmarks[i] if res.hand_world_landmarks else None
            norm = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
            # Map ROI-local coordinates back into full-frame space so everything
            # downstream (features, overlay) shares one coordinate system.
            norm[:, 0] = (norm[:, 0] * bw + ox) / max(1, fw)
            norm[:, 1] = (norm[:, 1] * bh + oy) / max(1, fh)
            w = (
                np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32)
                if world
                else np.zeros((21, 3), dtype=np.float32)
            )
            label = res.handedness[i][0].category_name if res.handedness else "Right"
            side = "L" if label.lower().startswith("l") else "R"
            score = float(res.handedness[i][0].score) if res.handedness else 0.0
            out[side] = Hand(side=side, score=score, norm=norm, world=w)
        return out

    # ------------------------------------------------------------------ public

    def process(self, frame: np.ndarray, ts: float | None = None) -> FrameState:
        t0 = time.perf_counter()
        ts = ts or time.perf_counter()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = _mp_img(image_format=_mp_format, data=rgb)
        ms = self._ts_ms(ts)

        state = FrameState(ts=ts, frame=frame, seq=self._seq)
        self._seq += 1

        pose_res = self._pose.detect_for_video(mp_img, ms)
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            state.pose_norm = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            state.pose_vis = np.array([p.visibility for p in lm], dtype=np.float32)
            if pose_res.pose_world_landmarks:
                wl = pose_res.pose_world_landmarks[0]
                state.pose_world = np.array([[p.x, p.y, p.z] for p in wl], dtype=np.float32)
            state.pose_score = float(np.mean(state.pose_vis))

        box = None
        if self.hand_roi and state.pose_norm is not None:
            box = self._hand_roi_box(state.pose_norm, w, h)

        if box is not None:
            bx0, by0, bx1, by1 = box
            crop = frame[by0:by1, bx0:bx1]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            hand_img = _mp_img(image_format=_mp_format, data=crop_rgb)
            hres = self._hands.detect_for_video(hand_img, self._ts_ms(time.perf_counter()))
            state.hands = self._hands_from_result(
                hres, (bx0, by0), (bx1 - bx0, by1 - by0), (w, h)
            )
            # The ROI is a guess: if the pose was slightly wrong we can crop the hands
            # straight out of frame. Falling back to the full image costs ~19 ms, so it
            # is rate-limited rather than run every frame.
            now = time.perf_counter()
            if not state.hands and now >= self._next_fallback:
                self._next_fallback = now + 0.2
                hres = self._hands.detect_for_video(mp_img, self._ts_ms(now))
                state.hands = self._hands_from_result(hres, (0, 0), (w, h), (w, h))
        else:
            hres = self._hands.detect_for_video(mp_img, self._ts_ms(time.perf_counter()))
            state.hands = self._hands_from_result(hres, (0, 0), (w, h), (w, h))

        infer = (time.perf_counter() - t0) * 1000.0
        if self._warmup > 0:
            # The first few inferences include TFLite graph allocation and are 5-10x
            # slower. Averaging them in made the UI report a terrifying 330 ms when the
            # steady state was 37 ms.
            self._warmup -= 1
            state.infer_ms = 0.0
        else:
            self._ema_infer = infer if self._ema_infer == 0 else 0.85 * self._ema_infer + 0.15 * infer
            state.infer_ms = self._ema_infer
        return state

    def close(self) -> None:
        self._pose.close()
        self._hands.close()
