"""First-run wizard.

The failure mode this prevents: a new user launches the app, sees an empty black video
panel, and concludes it is broken. Almost always the causes are mundane — no driver, the
wrong camera, standing too close. So the wizard checks all of them *before* handing over
to the dashboard, and it verifies the virtual pad end-to-end rather than assuming.

Steps:
  1. welcome + what to expect
  2. camera check (live frame, brightness sanity, pose detected)
  3. driver check (ViGEm present, XInput sees the pad)
  4. distance/positioning guidance with live feedback
  5. calibrated threshold suggestion
"""
from __future__ import annotations

import contextlib
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..input_backend import XInputReader
from ..types import FrameState
from .overlay import draw_skeleton

STEP_TITLES = [
    "Welcome",
    "Camera",
    "Controller driver",
    "Position yourself",
    "Thresholds",
]


class Wizard(QWidget):
    """Modal-ish first-run flow. Owns a private capture+tracker so it can verify
    things *before* the engine exists."""

    def __init__(self, engine, on_finish=None):
        super().__init__()
        self.engine = engine
        self.on_finish = on_finish
        self.step = 0
        self._capture = None
        self._tracker = None
        self._frame: np.ndarray | None = None
        self._state: FrameState | None = None
        self._legs_seen = 0
        self._legs_total = 0
        self.recommended = "default"

        self.setWindowTitle("AIRCTRL — first run")
        self.setMinimumSize(720, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(14)

        self.title = QLabel(STEP_TITLES[0])
        self.title.setObjectName("h1")
        root.addWidget(self.title)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        self.preview = QLabel("camera preview starts on the next step")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(240)
        self.preview.setStyleSheet(
            "background:#08090b; border:1px solid #1e242c; border-radius:9px; color:#5f6a76;"
        )

        self.stack.addWidget(self._make_welcome())
        self.stack.addWidget(self._make_camera())
        self.stack.addWidget(self._make_driver())
        self.stack.addWidget(self._make_position())
        self.stack.addWidget(self._make_thresholds())

        nav = QHBoxLayout()
        self.hint = QLabel("")
        self.hint.setObjectName("dim")
        nav.addWidget(self.hint, 1)
        self.back = QPushButton("Back")
        self.back.clicked.connect(self.go_back)
        nav.addWidget(self.back)
        self.next = QPushButton("Next")
        self.next.setObjectName("primary")
        self.next.clicked.connect(self.go_next)
        nav.addWidget(self.next)
        root.addLayout(nav)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(50)

        self._update_nav()

    # ------------------------------------------------------------------ pages

    def _page(self, *widgets) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        for item in widgets:
            if isinstance(item, str):
                label = QLabel(item)
                label.setWordWrap(True)
                layout.addWidget(label)
            else:
                layout.addWidget(item)
        layout.addStretch(1)
        return w

    def _make_welcome(self) -> QWidget:
        return self._page(
            "AIRCTRL turns your webcam into a game controller. Before you play, four quick "
            "checks — they catch the problems that make motion control look broken.",
            "<b>What you need</b>",
            "· Stand 1.5–3 m from the camera so it can see your whole body\n"
            "· Face a light source; avoid a bright window behind you\n"
            "· Close other apps that use the camera",
            "<b>Keys</b>",
            "F10 stops everything instantly · F9 starts/stops · F8 toggles the overlay",
        )

    def _make_camera(self) -> QWidget:
        self.camera_status = QLabel("checking…")
        self.camera_status.setObjectName("pill")
        btn = QPushButton("Re-check cameras")
        btn.clicked.connect(self._restart_capture)
        return self._page(
            "Live view. You should see the skeleton tracking your joints.",
            self.preview,
            self.camera_status,
            btn,
        )

    def _make_driver(self) -> QWidget:
        self.driver_status = QLabel("checking…")
        self.driver_status.setObjectName("pill")
        self.driver_detail = QLabel("")
        self.driver_detail.setWordWrap(True)
        self.driver_detail.setObjectName("dim")
        return self._page(
            "AIRCTRL presents itself to Windows as a real Xbox controller so games get "
            "analog sticks and triggers.",
            self.driver_status,
            self.driver_detail,
        )

    def _make_position(self) -> QWidget:
        self.position_status = QLabel("waiting…")
        self.position_status.setObjectName("pill")
        self.position_detail = QLabel("")
        self.position_detail.setWordWrap(True)
        return self._page(
            "Stand back so the camera can see your <b>hips and ankles</b>. "
            "This is what makes running, jumping and crouching detectable.",
            self.position_status,
            self.position_detail,
        )

    def _make_thresholds(self) -> QWidget:
        self.threshold_status = QLabel("")
        self.threshold_status.setWordWrap(True)
        self.apply_cal = QCheckBox("Apply the suggested thresholds when I finish")
        self.apply_cal.setChecked(True)
        return self._page(
            "AIRCTRL watched your movement while you went through the steps. It can tune "
            "the recognition thresholds to your body instead of shipping defaults.",
            self.threshold_status,
            self.apply_cal,
            "You can change any of this later in the Calibration tab.",
        )

    # ------------------------------------------------------------------ capture

    def _start_capture(self) -> None:
        from ..capture import Capture
        from ..engine import MODELS
        from ..tracker import Tracker

        if self._capture is not None:
            return
        try:
            self._capture = Capture(self.engine.cfg.camera_index, 1280, 720, 60, 640)
            self._capture.start()
            self._tracker = Tracker(MODELS, pose_model="pose_landmarker_lite.task")
        except Exception as exc:
            self._capture = None
            self.camera_status.setText(f"camera error: {exc}")
            self.camera_status.setObjectName("pillErr")
            self._restyle(self.camera_status)

    def _restart_capture(self) -> None:
        self._stop_capture()
        time.sleep(0.2)
        self._start_capture()

    def _stop_capture(self) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
        if self._capture is not None:
            self._capture.close()
            self._capture = None

    # ------------------------------------------------------------------ poll

    def _poll(self) -> None:
        if self.step in (1, 3) and self._capture is None:
            self._start_capture()

        if self._capture is None or self._tracker is None:
            return
        frame, ts, _seq = self._capture.latest()
        if frame is None:
            return
        if self.step in (1, 3):
            try:
                self._state = self._tracker.process(frame, ts)
            except Exception:
                return
            annotated = draw_skeleton(frame, self._state, mirror=True)
            h, w = annotated.shape[:2]
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            from PySide6.QtGui import QImage, QPixmap

            img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(
                QPixmap.fromImage(img).scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            if self.step == 1:
                self._evaluate_camera(frame)
            else:
                self._evaluate_position()

    @staticmethod
    def _restyle(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _set_pill(self, widget: QLabel, text: str, kind: str) -> None:
        widget.setText(text)
        widget.setObjectName(kind)
        self._restyle(widget)

    def _evaluate_camera(self, frame: np.ndarray) -> None:
        state = self._state
        bright = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        if bright < 38:
            self._set_pill(
                self.camera_status,
                "✗ too dark — add light, the camera cannot see detail",
                "pillErr",
            )
            return
        if bright > 215:
            self._set_pill(self.camera_status, "✗ blown out — reduce backlight", "pillErr")
            return
        if state is None or not state.has_pose():
            self._set_pill(
                self.camera_status,
                "⚠ camera works, no body detected — step back into frame",
                "pillWarn",
            )
            return
        self._set_pill(
            self.camera_status,
            f"✓ tracking you — pose confidence {state.pose_score:.2f}, {self._capture.fps:.0f} fps",
            "pillOk",
        )

    def _evaluate_position(self) -> None:
        state = self._state
        if state is None or state.pose_norm is None:
            self._set_pill(self.position_status, "waiting for you to step into frame…", "pillWarn")
            return
        # Enough of the body visible? Look at ankle visibility.
        from ..types import L_ANKLE, L_HIP, R_ANKLE, R_HIP

        self._legs_total += 1
        ankles = [float(state.pose_score)]
        try:
            ankle_y = (float(state.pose_norm[L_ANKLE][1]) + float(state.pose_norm[R_ANKLE][1])) / 2
            hip_y = (float(state.pose_norm[L_HIP][1]) + float(state.pose_norm[R_HIP][1])) / 2
            visible = state.visible(L_ANKLE) and state.visible(R_ANKLE) and (ankle_y - hip_y) > 0.10
            ankles.append(1.0 if visible else 0.0)
            if visible:
                self._legs_seen += 1
        except (IndexError, TypeError):
            ankles.append(0.0)

        if ankles[1] < 0.5:
            self._set_pill(
                self.position_status,
                "⚠ step further back — I can't see your legs yet",
                "pillWarn",
            )
            self.position_detail.setText(
                "Your hips are visible but your ankles are not. Running, jumping and "
                "crouching all depend on seeing your legs."
            )
        else:
            self._set_pill(
                self.position_status,
                "✓ full body visible — good distance",
                "pillOk",
            )
            self.position_detail.setText(
                "Try a few movements now: run in place, jump, crouch. "
                "AIRCTRL is learning your range."
            )

    # ------------------------------------------------------------------ nav

    def _update_nav(self) -> None:
        self.title.setText(STEP_TITLES[self.step])
        self.stack.setCurrentIndex(self.step)
        self.back.setEnabled(self.step > 0)
        self.next.setText("Finish" if self.step == len(STEP_TITLES) - 1 else "Next")
        hints = [
            "",
            "Watch for the skeleton to follow you.",
            "",
            "Hips and ankles both in frame is the goal.",
            "",
        ]
        self.hint.setText(hints[self.step])

        if self.step == 2:
            self._check_driver()
        if self.step == 4:
            self._check_thresholds()

    def _check_driver(self) -> None:
        status = self.engine.backend.status
        reader = XInputReader()
        visible = reader.read() is not None if reader.available else False

        if self.engine.backend.name == "vigem" and visible:
            self._set_pill(self.driver_status, "✓ virtual Xbox pad ready and visible to Windows", "pillOk")
            self.driver_detail.setText(
                "ViGEmBus is installed and Windows enumerates the virtual pad. "
                "Head to gamepad-tester.com with a browser if you ever want to double-check."
            )
        elif self.engine.backend.name == "vigem":
            self._set_pill(self.driver_status, "⚠ pad created but Windows has not listed it yet", "pillWarn")
            self.driver_detail.setText(
                "This usually resolves on the next frame. If it persists, reboot after installing "
                "ViGEmBus, then run: .venv\\Scripts\\python.exe -m airctrl --check"
            )
        else:
            self._set_pill(self.driver_status, f"⚠ {status}", "pillWarn")
            self.driver_detail.setText(
                "Without ViGEmBus, AIRCTRL falls back to keyboard injection: it still works, but "
                "you lose analog sticks and triggers — so 'steer 40% left' becomes a key press.\n\n"
                "Install it with:  powershell -ExecutionPolicy Bypass -File scripts\\install_vigem.ps1"
            )

    def _check_thresholds(self) -> None:
        suggestions = self.engine.auto.suggest()
        lines = []
        if suggestions:
            lines.append(
                f"Based on {self.engine.auto.samples} frames of your movement, these "
                "thresholds suit your body better than the defaults:"
            )
            lines.append("")
            lines.extend(f"   {k} = {v}" for k, v in sorted(suggestions.items()))
        else:
            lines.append(
                "Not enough movement observed yet. The defaults are sensible for most "
                "people — come back to Calibration after a minute of play and press "
                "'Apply suggestions'."
            )
            self.apply_cal.setEnabled(False)

        # Recommend a profile from what the camera could actually see. Standing at a desk
        # the legs are never in frame, so a footstep-driven profile silently does nothing.
        legs_visible = self._legs_seen
        lines.append("")
        if legs_visible:
            lines.append(
                "Your legs were visible, so any profile works. Start with "
                "profiles/silenthill2.yaml or profiles/default.yaml."
            )
            self.recommended = "silenthill2"
        else:
            lines.append(
                "Your legs were NOT in frame, so footsteps cannot drive movement — "
                "walking-in-place will do nothing in the walking profiles. Use the "
                "'desk' profile: it moves from torso lean and hand position instead, "
                "and is auto-centred on your sitting posture."
            )
            lines.append("")
            lines.append("   Load it in the Profiles tab, or run with --profile desk")
            self.recommended = "desk"

        self.threshold_status.setText("\n".join(lines))

    def go_next(self) -> None:
        if self.step == len(STEP_TITLES) - 1:
            self.finish()
            return
        self.step += 1
        if self.step == 3 and self._capture is not None:
            pass  # keep the stream alive between the camera and position steps
        self._update_nav()

    def go_back(self) -> None:
        if self.step > 0:
            self.step -= 1
            self._update_nav()

    def finish(self) -> None:
        # Apply the recommended profile, not just recommend it. Ending the wizard on a
        # profile that cannot work at the user's camera distance is how "it doesn't work
        # at all" happens.
        with contextlib.suppress(Exception):
            from ..mapping import Profile
            from ..paths import profiles_dir

            path = profiles_dir() / f"{self.recommended}.yaml"
            if path.exists() and self.engine.profile.name != Profile.load(path).name:
                self.engine.set_profile(Profile.load(path))

        if self.apply_cal.isChecked():
            suggestions = self.engine.auto.suggest()
            if suggestions:
                calib = self.engine.calib.merged(**suggestions)
                self.engine.apply_calibration(calib)
        self._stop_capture()
        self._timer.stop()
        if self.on_finish:
            self.on_finish()
        self.close()

    def closeEvent(self, event) -> None:
        self._stop_capture()
        self._timer.stop()
        super().closeEvent(event)
