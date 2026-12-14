"""Main window: live camera, signal monitor, virtual pad, profile and calibration.

The whole window is driven by a single 30 Hz timer reading `engine.snapshot()`.
No Qt object is touched from the engine threads — that is the rule that keeps this
stable over hours of play.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..calibration import Calibration
from ..engine import Engine, EngineConfig, Snapshot
from ..gestures import frame_vector
from ..input_backend import XInputReader
from ..mapping import Profile
from .overlay import draw_skeleton
from .tuning import TuningTab
from .widgets import PadView, SignalBar, Sparkline

ROOT = Path(__file__).resolve().parent.parent.parent
PROFILES_DIR = ROOT / "profiles"

# Signals worth showing in the monitor, in display order.
MONITOR_SIGNALS: list[tuple[str, str, bool]] = [
    ("body.lean.x", "lean x", True),
    ("body.lean.z", "lean z", True),
    ("body.crouch", "crouch", False),
    ("body.jump", "jump", False),
    ("body.speed", "speed", False),
    ("body.cadence", "cadence", False),
    ("body.stance", "stance", True),
    ("hand.L.grip", "L grip", False),
    ("hand.R.grip", "R grip", False),
    ("hand.L.pinch", "L pinch", False),
    ("hand.R.pinch", "R pinch", False),
    ("hand.R.trigger", "R trigger", False),
    ("hand.R.aim.yaw", "aim yaw", True),
    ("hand.R.aim.pitch", "aim pitch", True),
    ("motion.punch.L", "punch L", False),
    ("motion.punch.R", "punch R", False),
    ("motion.swing.R", "swing R", False),
    ("prop.wheel.angle", "wheel", True),
]


class VideoView(QLabel):
    """Renders the annotated camera frame, scaled with correct aspect."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background:#08090b; border:1px solid #1e242c; border-radius:9px;")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._last_size = (0, 0)

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        if self._last_size != (w, h):
            self._last_size = (w, h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(img)
        self.setPixmap(
            pix.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class DashboardTab(QWidget):
    def __init__(self, engine: Engine, window: MainWindow):
        super().__init__()
        self.engine = engine
        self.window = window
        self.xinput = XInputReader()
        self._os_reader_fail = 0

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # ---------------- left: video + hud
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(8)

        self.video = VideoView()
        lv.addWidget(self.video, 1)

        stats = QFrame()
        stats.setObjectName("card")
        sg = QGridLayout(stats)
        sg.setContentsMargins(10, 7, 10, 7)
        sg.setHorizontalSpacing(16)
        self.lbl_fps = self._stat(sg, 0, 0, "capture")
        self.lbl_infer = self._stat(sg, 0, 2, "inference")
        self.lbl_latency = self._stat(sg, 0, 4, "motion→pad")
        self.lbl_backend = self._stat(sg, 1, 0, "backend")
        self.lbl_modes = self._stat(sg, 1, 2, "modes")
        self.lbl_state = self._stat(sg, 1, 4, "state")
        self.lbl_neutral = self._stat(sg, 2, 0, "neutral")
        self.lbl_legs = self._stat(sg, 2, 2, "legs")
        self.lbl_input = self._stat(sg, 2, 4, "input source")
        lv.addWidget(stats)

        split.addWidget(left)

        # ---------------- right: signals + pad
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(8)

        pad_box = QGroupBox("VIRTUAL PAD")
        pb = QVBoxLayout(pad_box)
        pb.setContentsMargins(6, 4, 6, 6)
        self.pad_view = PadView()
        pb.addWidget(self.pad_view)
        rv.addWidget(pad_box, 0)

        sig_box = QGroupBox("SIGNALS")
        sb = QVBoxLayout(sig_box)
        sb.setContentsMargins(8, 4, 8, 8)
        sb.setSpacing(2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(1)
        self.bars: dict[str, SignalBar] = {}
        for name, label, bipolar in MONITOR_SIGNALS:
            bar = SignalBar(label, bipolar)
            self.bars[name] = bar
            il.addWidget(bar)
        il.addStretch(1)
        scroll.setWidget(inner)
        sb.addWidget(scroll)
        rv.addWidget(sig_box, 1)

        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([700, 400])

    @staticmethod
    def _stat(grid: QGridLayout, row: int, col: int, title: str) -> QLabel:
        t = QLabel(title.upper())
        t.setObjectName("dim")
        f = t.font()
        f.setPointSizeF(7.5)
        t.setFont(f)
        v = QLabel("—")
        v.setObjectName("mono")
        grid.addWidget(t, row * 2, col, 1, 2)
        grid.addWidget(v, row * 2 + 1, col, 1, 2)
        return v

    def refresh(self, snap: Snapshot) -> None:
        if snap.state is not None and snap.state.frame is not None:
            self.video.set_frame(draw_skeleton(snap.state.frame, snap.state, mirror=self.engine.cfg.mirror))

        for name, bar in self.bars.items():
            bar.set_value(snap.signals.get(name, 0.0), snap.confidences.get(name, 1.0))

        os_pad = None
        if self.xinput.available:
            os_pad = self.xinput.read()
        self.pad_view.set_pad(snap.pad, os_pad)

        self.lbl_fps.setText(f"{snap.capture_fps:.0f} fps")
        self.lbl_infer.setText(f"{snap.infer_ms:.0f} ms")
        lat = snap.latency_ms
        self.lbl_latency.setText(f"{lat:.0f} ms")
        self.lbl_latency.setStyleSheet("color:#7ee0a0;" if lat < 60 else "color:#e0b45c;" if lat < 100 else "color:#e88a8a;")
        self.lbl_backend.setText(snap.backend)
        self.lbl_modes.setText(", ".join(sorted(snap.active_modes)) or "—")
        self.lbl_state.setText("RUNNING" if snap.running else "STOPPED")

        # Centering state. Without this the app silently subtracts a number the user
        # cannot see, and "why is it different now" becomes unanswerable.
        if snap.centering:
            self.lbl_neutral.setText("learning…")
            self.lbl_neutral.setStyleSheet("color:#e0b45c;")
        elif snap.neutral:
            worst = max(snap.neutral.values(), key=abs)
            self.lbl_neutral.setText(f"{worst:+.2f} max")
            self.lbl_neutral.setStyleSheet("color:#7ee0a0;")
        else:
            self.lbl_neutral.setText("—")
            self.lbl_neutral.setStyleSheet("")

        if snap.legs_visible:
            self.lbl_legs.setText("visible")
            self.lbl_legs.setStyleSheet("color:#7ee0a0;")
            self.lbl_input.setText("footfalls")
        else:
            self.lbl_legs.setText("out of frame")
            self.lbl_legs.setStyleSheet("color:#e0b45c;")
            self.lbl_input.setText("torso bob")


class CalibrationTab(QWidget):
    """Sensor range + thresholds, with auto-calibration suggestions applied by the user."""

    def __init__(self, engine: Engine, window: MainWindow):
        super().__init__()
        self.engine = engine
        self.window = window
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        top = QHBoxLayout()
        title = QLabel("Calibration")
        title.setObjectName("h1")
        top.addWidget(title)
        top.addStretch(1)
        self.btn_auto = QPushButton("Apply suggestions")
        self.btn_auto.clicked.connect(self.apply_suggestions)
        top.addWidget(self.btn_auto)
        self.lbl_suggest = QLabel("collecting data…")
        self.lbl_suggest.setObjectName("pill")
        top.addWidget(self.lbl_suggest)
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 8, 0, 8)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)

        self.fields: dict[str, QDoubleSpinBox] = {}
        specs = [
            ("Motion", [
                ("lean_full", "Full lean at", 0.05, 2.0, 0.01, "How far you lean for full stick deflection"),
                ("jump_speed", "Jump at", 0.3, 12.0, 0.05, "Hip rise speed counted as a jump"),
                ("crouch_depth", "Crouch at", 0.1, 1.0, 0.01, "Knee bend counted as a crouch"),
                ("punch_speed", "Punch at", 0.5, 9.0, 0.05, "Wrist speed counted as a full punch"),
                ("punch_reach", "Punch reach", 0.3, 1.0, 0.01, "Arm extension at full punch"),
            ]),
            ("Locomotion", [
                ("walk_hz", "Walk pace", 0.2, 4.0, 0.01, "Step rate treated as walking"),
                ("sprint_hz", "Sprint pace", 0.5, 6.0, 0.01, "Step rate treated as sprinting"),
            ]),
            ("Hands", [
                ("pinch_closed", "Pinch closed", 0.1, 1.0, 0.01, "Pinch depth counted as closed"),
                ("trigger_close", "Trigger travel", 0.05, 1.0, 0.01, "Thumb travel to full trigger"),
                ("wheel_span", "Wheel span", 0.05, 1.0, 0.01, "Hand separation for the virtual wheel"),
            ]),
        ]

        row = 0
        for section, items in specs:
            hdr = QLabel(section.upper())
            hdr.setObjectName("dim")
            f = hdr.font()
            f.setPointSizeF(7.5)
            f.setBold(True)
            hdr.setFont(f)
            grid.addWidget(hdr, row, 0, 1, 3)
            row += 1
            for key, label, lo, hi, step, tip in items:
                lab = QLabel(label)
                lab.setToolTip(tip)
                box = QDoubleSpinBox()
                box.setRange(lo, hi)
                box.setSingleStep(step)
                box.setDecimals(3 if step < 0.05 else 2)
                box.setValue(float(getattr(engine.calib, key)))
                box.setFixedWidth(96)
                box.valueChanged.connect(lambda v, k=key: self._set(k, v))
                self.fields[key] = box
                grid.addWidget(lab, row, 0)
                grid.addWidget(box, row, 1)
                grid.addWidget(QLabel(tip), row, 2)
                row += 1

        grid.setColumnStretch(2, 1)
        grid.setRowStretch(row, 1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        self.btn_save = QPushButton("Save calibration")
        self.btn_save.clicked.connect(self.save)
        bottom.addWidget(self.btn_save)
        bottom.addStretch(1)
        rst = QPushButton("Reset to defaults")
        rst.clicked.connect(self.reset)
        bottom.addWidget(rst)
        outer.addLayout(bottom)

    def _set(self, key: str, value: float) -> None:
        setattr(self.engine.calib, key, float(value))
        self.engine.bus.calib = self.engine.calib

    def apply_suggestions(self) -> None:
        sug = self.engine.auto.suggest()
        if not sug:
            QMessageBox.information(
                self, "Not enough data", "Play for a minute or two with the sandbox profile first, "
                "then come back and apply suggestions."
            )
            return
        for k, v in sug.items():
            if k in self.fields:
                self.fields[k].setValue(float(v))
        self.engine.bus.reset_filters()
        QMessageBox.information(self, "Applied", "Calibration updated from your observed movement:\n\n" +
                                "\n".join(f"{k} = {v}" for k, v in sug.items()))

    def save(self) -> None:
        self.engine.calib.save(self.engine.cfg.data_dir / self.engine.cfg.calibration_file)
        self.window.flash("Calibration saved")

    def reset(self) -> None:
        self.engine.apply_calibration(Calibration())
        for k, box in self.fields.items():
            box.setValue(float(getattr(self.engine.calib, k)))
        self.window.flash("Calibration reset")

    def refresh(self, snap: Snapshot) -> None:
        if snap.suggestions:
            self.lbl_suggest.setText(f"{len(snap.suggestions)} suggestion(s) ready")
            self.lbl_suggest.setObjectName("pillOk")
        else:
            self.lbl_suggest.setText("collecting data…")
            self.lbl_suggest.setObjectName("pill")
        self.lbl_suggest.style().unpolish(self.lbl_suggest)
        self.lbl_suggest.style().polish(self.lbl_suggest)


class ProfileTab(QWidget):
    def __init__(self, engine: Engine, window: MainWindow):
        super().__init__()
        self.engine = engine
        self.window = window
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        top = QHBoxLayout()
        t = QLabel("Profiles")
        t.setObjectName("h1")
        top.addWidget(t)
        top.addStretch(1)
        self.btn_edit = QPushButton("Edit mappings…")
        self.btn_edit.clicked.connect(self.open_editor)
        top.addWidget(self.btn_edit)
        self.btn_reload = QPushButton("Reload")
        self.btn_reload.clicked.connect(self.populate)
        top.addWidget(self.btn_reload)
        outer.addLayout(top)

        self.list = QListWidget()
        self.list.setFixedWidth(240)
        self.list.currentItemChanged.connect(self._preview)
        outer_h = QHBoxLayout()
        outer_h.addWidget(self.list)

        detail = QVBoxLayout()
        detail.setSpacing(6)
        self.lbl_name = QLabel("—")
        self.lbl_name.setObjectName("h2")
        self.lbl_desc = QLabel("")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setObjectName("dim")
        self.lbl_counts = QLabel("")
        self.lbl_counts.setObjectName("pill")
        self.preview = QLabel("")
        self.preview.setObjectName("mono")
        self.preview.setWordWrap(True)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.preview.setStyleSheet("background:#0d1013; border:1px solid #1e242c; border-radius:7px; padding:10px;")
        self.preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.btn_apply = QPushButton("Apply profile")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.clicked.connect(self.apply)

        detail.addWidget(self.lbl_name)
        detail.addWidget(self.lbl_desc)
        detail.addWidget(self.lbl_counts)
        detail.addWidget(self.preview, 1)
        detail.addWidget(self.btn_apply)
        outer_h.addLayout(detail, 1)
        outer.addLayout(outer_h, 1)

        hint = QLabel(
            "Profiles are plain YAML in the profiles/ folder. Edit one, press Reload, apply — "
            "no restart, no code."
        )
        hint.setObjectName("dim")
        hint.setWordWrap(True)
        outer.addWidget(hint)

        self.populate()

    def populate(self) -> None:
        current = self.list.currentItem().text() if self.list.currentItem() else None
        self.list.clear()
        if not PROFILES_DIR.exists():
            return
        for path in sorted(PROFILES_DIR.glob("*.yaml")):
            item = QListWidgetItem(path.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.list.addItem(item)
            if current and path.stem == current:
                self.list.setCurrentItem(item)
        if self.list.count() and self.list.currentItem() is None:
            self.list.setCurrentRow(0)

    def open_editor(self) -> None:
        """Open the mapping editor in a dialog, and pick up any edits on close."""
        from PySide6.QtWidgets import QDialog

        from .profile_editor import ProfileEditor

        dlg = QDialog(self)
        dlg.setWindowTitle("Profile editor")
        dlg.resize(980, 620)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(0, 0, 0, 0)
        editor = ProfileEditor(PROFILES_DIR, on_saved=lambda p: self.window.flash(f"Saved {p.name}"))
        layout.addWidget(editor)
        dlg.exec()
        self.populate()
        self.window.flash("Profiles reloaded")

    def current_path(self):
        """Path of the profile highlighted in the list, if any."""
        item = self.list.currentItem()
        if item is None:
            return None
        return Path(item.data(Qt.ItemDataRole.UserRole))

    def _preview(self, *_args) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        try:
            prof = Profile.load(path)
        except Exception as exc:
            self.lbl_name.setText(item.text())
            self.lbl_desc.setText("")
            self.lbl_counts.setText("INVALID")
            self.preview.setText(str(exc))
            return
        problems = prof.validate()
        self.lbl_name.setText(prof.name)
        self.lbl_desc.setText(prof.description or "No description.")
        self.lbl_counts.setText(f"{len(prof.axes)} axes · {len(prof.buttons)} buttons · {len(prof.modes)} modes")
        lines = []
        for a in prof.axes:
            extra = []
            if a.deadzone:
                extra.append(f"dz {a.deadzone}")
            if a.curve != 1.0:
                extra.append(f"curve {a.curve}")
            if a.response_ms:
                extra.append(f"{a.response_ms:.0f}ms")
            lines.append(f"AXIS  {a.target:<12} ← {a.source}" + (f"   ({', '.join(extra)})" if extra else ""))
        for b in prof.buttons:
            lines.append(f"BTN   {b.target:<12} ← {b.source}" + (f"  when {b.when}" if b.when else ""))
        for m in prof.modes:
            lines.append(f"MODE  {m.name}: {m.enter}")
        if problems:
            lines.append("")
            lines.append("PROBLEMS:")
            lines.extend(f"  · {p}" for p in problems)
        self.preview.setText("\n".join(lines) or "empty profile")

    def apply(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        try:
            prof = Profile.load(Path(item.data(Qt.ItemDataRole.UserRole)))
        except Exception as exc:
            QMessageBox.critical(self, "Cannot load profile", str(exc))
            return
        problems = prof.validate()
        if problems:
            QMessageBox.warning(self, "Profile has problems", "\n".join(problems))
        self.engine.set_profile(prof)
        self.window.flash(f"Profile applied: {prof.name}")
        # Tuning must follow the active profile, or its sliders would edit the previous
        # one's mappings while the engine runs a different profile.
        self.window.tuning.rebuild()


class GestureTab(QWidget):
    def __init__(self, engine: Engine, window: MainWindow):
        super().__init__()
        self.engine = engine
        self.window = window
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        t = QLabel("Custom gestures")
        t.setObjectName("h1")
        outer.addWidget(t)
        sub = QLabel(
            "Perform a movement 3 times and it becomes a signal you can map. No training step, "
            "no model file — recognition compares your motion directly."
        )
        sub.setObjectName("dim")
        sub.setWordWrap(True)
        outer.addWidget(sub)

        row = QHBoxLayout()
        self.name = QComboBox()
        self.name.setEditable(True)
        self.name.addItems(["slash", "uppercut", "spin", "throw"])
        self.name.setMinimumWidth(180)
        row.addWidget(QLabel("Name"))
        row.addWidget(self.name)
        self.btn_rec = QPushButton("Record 2s")
        self.btn_rec.setObjectName("primary")
        self.btn_rec.clicked.connect(self.record)
        row.addWidget(self.btn_rec)
        self.btn_del = QPushButton("Delete")
        row.addWidget(self.btn_del)
        row.addStretch(1)
        outer.addLayout(row)

        self.list = QListWidget()
        outer.addWidget(self.list, 1)
        self.btn_del.clicked.connect(self.delete_selected)

        self.status = QLabel("")
        self.status.setObjectName("pill")
        outer.addWidget(self.status)

        self.refresh_list()

    def record(self) -> None:
        name = self.name.currentText().strip()
        if not name:
            return
        self.engine.gesture_lib.start_recording(name, 2.0)
        self.status.setText(f"recording '{name}'… perform the move now")
        self.status.setObjectName("pillWarn")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def delete_selected(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.engine.gesture_lib.drop(item.text())
        self.refresh_list()

    def refresh_list(self) -> None:
        self.list.clear()
        for name, g in self.engine.gesture_lib.gestures.items():
            self.list.addItem(f"{name}   —   {len(g.templates)} take(s)")

    def refresh(self, snap: Snapshot) -> None:
        if snap.recording:
            self.status.setText(f"recording '{snap.recording}'…")
            return
        if self.engine.gesture_lib.gestures and snap.gesture_scores:
            best = max(snap.gesture_scores.items(), key=lambda kv: kv[1])
            self.status.setText(f"best match: {best[0]} ({best[1]:.2f})")
            self.status.setObjectName("pillOk")
        else:
            self.status.setText("no gestures recorded yet")
            self.status.setObjectName("pill")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        if self.list.count() != len(self.engine.gesture_lib.gestures):
            self.refresh_list()


class MainWindow(QWidget):
    def __init__(self, engine: Engine):
        super().__init__()
        self.engine = engine
        self.setWindowTitle("AIRCTRL")
        self.resize(1240, 780)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------------- header
        header = QFrame()
        header.setFixedHeight(54)
        header.setStyleSheet("background:#0b0d10; border-bottom:1px solid #1a2027;")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 8, 16, 8)
        logo = QLabel("AIRCTRL")
        logo.setObjectName("h1")
        hl.addWidget(logo)
        tag = QLabel("your body is the controller")
        tag.setObjectName("dim")
        hl.addWidget(tag)
        hl.addStretch(1)

        self.pill_track = QLabel("tracking —")
        self.pill_track.setObjectName("pill")
        hl.addWidget(self.pill_track)

        self.btn_start = QPushButton("Start")
        self.btn_start.setObjectName("primary")
        self.btn_start.setFixedWidth(90)
        self.btn_start.clicked.connect(self.toggle_run)
        hl.addWidget(self.btn_start)

        self.btn_panic = QPushButton("STOP  (F10)")
        self.btn_panic.setObjectName("danger")
        self.btn_panic.setFixedWidth(110)
        self.btn_panic.clicked.connect(self.panic)
        hl.addWidget(self.btn_panic)

        self.btn_overlay = QPushButton("HUD")
        self.btn_overlay.setCheckable(True)
        self.btn_overlay.setFixedWidth(60)
        self.btn_overlay.setToolTip("Click-through HUD over borderless games (F8)")
        self.btn_overlay.clicked.connect(self.toggle_overlay)
        hl.addWidget(self.btn_overlay)

        self.btn_recenter = QPushButton("Recenter")
        self.btn_recenter.setFixedWidth(84)
        self.btn_recenter.setToolTip(
            "Stand in your neutral pose and press this so the app learns where 'zero' is\n"
            "for you. F7."
        )
        self.btn_recenter.clicked.connect(self.recenter)
        hl.addWidget(self.btn_recenter)

        root.addWidget(header)

        # ---------------- tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs, 1)

        self.dash = DashboardTab(engine, self)
        self.calib = CalibrationTab(engine, self)
        self.profiles = ProfileTab(engine, self)
        self.tuning = TuningTab(engine, self)
        self.gestures = GestureTab(engine, self)
        self.tabs.addTab(self.dash, "Live")
        self.tabs.addTab(self.tuning, "Tuning")
        self.tabs.addTab(self.calib, "Calibration")
        self.tabs.addTab(self.profiles, "Profiles")
        self.tabs.addTab(self.gestures, "Gestures")

        # ---------------- footer
        foot = QFrame()
        foot.setFixedHeight(26)
        foot.setStyleSheet("background:#0b0d10; border-top:1px solid #1a2027;")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(16, 0, 16, 0)
        self.status = QLabel("ready")
        self.status.setObjectName("dim")
        fl.addWidget(self.status)
        fl.addStretch(1)
        self.backend_label = QLabel(engine.backend.status)
        self.backend_label.setObjectName("dim")
        fl.addWidget(self.backend_label)
        root.addWidget(foot)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    _overlay = None
    overlay_requested = False

    def set_overlay(self, controller) -> None:
        """Handed in by the entry point after the window exists."""
        self._overlay = controller

    def current_profile_path(self):
        """Path of the profile currently loaded, for saving tuning changes."""
        return self.profiles.current_path()

    def reload_profile_view(self) -> None:
        self.profiles.populate()
        self.tuning.rebuild()

    # ------------------------------------------------------------------ actions

    def flash(self, message: str) -> None:
        self.status.setText(message)
        QTimer.singleShot(4000, lambda: self.status.setText("ready"))

    def recenter(self) -> None:
        """Learn the neutral pose from the next ~1.5 seconds."""
        self.engine.recenter()
        self.flash("learning your neutral pose — stand still for a moment")

    def toggle_overlay(self) -> None:
        self.overlay_requested = self.btn_overlay.isChecked()
        if self._overlay is None or self._overlay.overlay is None:
            self.flash("HUD not started — relaunch with --overlay")
            self.btn_overlay.setChecked(False)
            return
        visible = self._overlay.toggle()
        self.btn_overlay.setChecked(visible)
        self.flash("HUD shown" if visible else "HUD hidden")

    def toggle_run(self) -> None:
        if self.engine.running:
            self.engine.stop()
            self.btn_start.setText("Start")
            self.flash("engine stopped")
        else:
            try:
                self.engine.start()
            except Exception as exc:
                QMessageBox.critical(self, "Cannot start", str(exc))
                return
            self.engine.resume()
            self.btn_start.setText("Stop")
            self.flash("engine running")

    def panic(self) -> None:
        self.engine.panic()
        self.flash("PANIC — output neutralised")
        self.backend_label.setText(self.engine.backend.status)

    # ------------------------------------------------------------------ tick

    def _tick(self) -> None:
        try:
            snap = self.engine.snapshot()
        except Exception as exc:
            self.status.setText(f"snapshot error: {exc}")
            return

        current = self.tabs.currentWidget()
        if current is self.dash:
            self.dash.refresh(snap)
        elif current is self.tuning:
            self.tuning.refresh(snap)
        elif current is self.calib:
            self.calib.refresh(snap)
        elif current is self.gestures:
            self.gestures.refresh(snap)

        if snap.state is not None:
            conf = snap.state.pose_score if snap.state.has_pose() else 0.0
            hands = len(snap.state.hands)
            self.pill_track.setText(f"pose {conf:.2f} · hands {hands}")
            self.pill_track.setObjectName("pillOk" if conf > 0.5 and hands else "pillWarn")
        else:
            self.pill_track.setText("no tracking")
            self.pill_track.setObjectName("pillErr")
        self.pill_track.style().unpolish(self.pill_track)
        self.pill_track.style().polish(self.pill_track)

        err = self.engine.error
        if err:
            self.status.setText(err)
