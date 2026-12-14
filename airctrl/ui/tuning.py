"""Live tuning: see what each axis is receiving, and fix it without editing YAML.

Why this exists
---------------
Profile deadzones and curves are educated guesses. Whether 0.18 is the right deadzone
depends on your body, your camera and your distance, and no author can pick it for you.
Without a tuning surface the only options are "it's wrong" or "hand-edit YAML and
restart", both of which are bad.

So each axis gets a live readout of both ends of its own pipeline:

    input (after centring)  ->  deadzone/curve/sensitivity  ->  output (what the pad sends)

When something feels wrong you can see which stage is at fault. A stick that is pinned
while you stand still has a non-zero *input*: that is a centring problem. A stick that
barely moves when you move a lot has a large *deadzone* or low *sensitivity*: that is a
tuning problem. Those are different fixes and the screenshot alone cannot tell them apart.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..mapping import STICK_TARGETS


class AxisRow(QWidget):
    """One axis: live input, live output, and the knobs that shape between them."""

    def __init__(self, amap, engine, window, on_change):
        super().__init__()
        self.amap = amap
        self.engine = engine
        self.on_change = on_change

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(10)

        label = QLabel(f"{amap.target}")
        label.setObjectName("mono")
        label.setFixedWidth(96)
        row.addWidget(label)

        source = QLabel(amap.source)
        source.setObjectName("dim")
        source.setFixedWidth(150)
        source.setToolTip("The signal feeding this axis")
        row.addWidget(source)

        # --- live in / out
        self.lbl_in = QLabel("+0.00")
        self.lbl_in.setObjectName("mono")
        self.lbl_in.setFixedWidth(54)
        self.lbl_in.setToolTip("Signal value after auto-centring. Must sit near 0 when you rest.")
        row.addWidget(self.lbl_in)

        arrow = QLabel("→")
        arrow.setObjectName("dim")
        row.addWidget(arrow)

        self.bar_out = QSlider(Qt.Orientation.Horizontal)
        self.bar_out.setRange(-100, 100)
        self.bar_out.setEnabled(False)  # display only
        self.bar_out.setFixedWidth(140)
        self.bar_out.setToolTip("What the virtual pad is sending")
        row.addWidget(self.bar_out)

        self.lbl_out = QLabel("+0.00")
        self.lbl_out.setObjectName("mono")
        self.lbl_out.setFixedWidth(54)
        row.addWidget(self.lbl_out)

        # --- knobs
        row.addWidget(QLabel("deadzone"))
        self.dz = QDoubleSpinBox()
        self.dz.setRange(0.0, 0.9)
        self.dz.setSingleStep(0.02)
        self.dz.setDecimals(2)
        self.dz.setValue(amap.deadzone)
        self.dz.setFixedWidth(70)
        self.dz.valueChanged.connect(self._apply)
        row.addWidget(self.dz)

        row.addWidget(QLabel("curve"))
        self.curve = QDoubleSpinBox()
        self.curve.setRange(0.3, 3.0)
        self.curve.setSingleStep(0.1)
        self.curve.setDecimals(2)
        self.curve.setValue(amap.curve)
        self.curve.setFixedWidth(70)
        self.curve.valueChanged.connect(self._apply)
        row.addWidget(self.curve)

        self.invert = QCheckBox("invert")
        self.invert.setChecked(amap.invert_source)
        self.invert.setToolTip("Flip the sign of this axis if it moves the wrong way")
        self.invert.toggled.connect(self._apply)
        row.addWidget(self.invert)

        self.centered = QCheckBox("centre")
        self.centered.setChecked(amap.centered())
        self.centered.setToolTip(
            "Measure relative to your neutral pose.\n"
            "Off means absolute values are passed straight through, which is almost\n"
            "always wrong for a stick — it will hold the axis over while you rest."
        )
        self.centered.toggled.connect(self._apply)
        row.addWidget(self.centered)

        row.addStretch(1)

    def _apply(self) -> None:
        self.amap.deadzone = float(self.dz.value())
        self.amap.curve = float(self.curve.value())
        self.amap.invert_source = self.invert.isChecked()
        self.amap.center = self.centered.isChecked()
        self.on_change()

    def refresh(self, snap) -> None:
        value_in = snap.axis_input.get(self.amap.target, 0.0)
        value_out = snap.axis_output.get(self.amap.target, 0.0)

        self.lbl_in.setText(f"{value_in:+.2f}")
        if abs(value_in) > 0.30 and abs(value_out) < 0.02:
            # Receiving something, sending nothing: the deadzone is eating it.
            self.lbl_in.setStyleSheet("color:#e0b45c;")
        elif abs(value_in) > 0.30:
            self.lbl_in.setStyleSheet("color:#7ee0a0;")
        else:
            self.lbl_in.setStyleSheet("color:#8792a1;")

        self.lbl_out.setText(f"{value_out:+.2f}")
        self.bar_out.setValue(int(max(-1.0, min(1.0, value_out)) * 100))


class TuningTab(QWidget):
    def __init__(self, engine, window):
        super().__init__()
        self.engine = engine
        self.window = window
        self.rows: list[AxisRow] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        title = QLabel("Tuning")
        title.setObjectName("h1")
        outer.addWidget(title)

        hint = QLabel(
            "Live values for every axis in the active profile. Stand normally: "
            "<b>input</b> should read near zero. If it does not, press Recenter. "
            "If an axis moves the wrong way, tick <b>invert</b>. Changes apply instantly."
        )
        hint.setWordWrap(True)
        hint.setObjectName("dim")
        outer.addWidget(hint)

        # ---------------- global response
        gbox = QGroupBox("RESPONSE")
        gl = QGridLayout(gbox)
        gl.setContentsMargins(10, 6, 10, 8)

        gl.addWidget(QLabel("Sensitivity"), 0, 0)
        self.sens = QSlider(Qt.Orientation.Horizontal)
        self.sens.setRange(30, 300)  # 0.3 .. 3.0
        self.sens.setValue(int(engine.calib.sensitivity * 100))
        self.sens.setFixedWidth(240)
        gl.addWidget(self.sens, 0, 1)
        self.lbl_sens = QLabel(f"{engine.calib.sensitivity:.1f}")
        self.lbl_sens.setObjectName("mono")
        gl.addWidget(self.lbl_sens, 0, 2)
        gl.addWidget(
            QLabel("how far you must move before the axis responds at all"), 0, 3
        )

        gl.addWidget(QLabel("Smoothing"), 1, 0)
        self.smooth = QSlider(Qt.Orientation.Horizontal)
        self.smooth.setRange(30, 400)  # 0.3 .. 4.0
        self.smooth.setValue(int(engine.calib.smoothing * 100))
        self.smooth.setFixedWidth(240)
        gl.addWidget(self.smooth, 1, 1)
        self.lbl_smooth = QLabel(f"{engine.calib.smoothing:.1f}")
        self.lbl_smooth.setObjectName("mono")
        gl.addWidget(self.lbl_smooth, 1, 2)
        gl.addWidget(QLabel("higher is steadier but slightly slower"), 1, 3)

        self.sens.valueChanged.connect(self._response_changed)
        self.smooth.valueChanged.connect(self._response_changed)
        outer.addWidget(gbox)

        # ---------------- axes
        abox = QGroupBox("AXES")
        al = QVBoxLayout(abox)
        al.setContentsMargins(8, 4, 8, 8)
        head = QHBoxLayout()
        for text, width in (
            ("target", 96), ("source", 150), ("input", 54), ("", 12), ("output", 140),
            ("", 54), ("", 70), ("", 70), ("", 60), ("", 70),
        ):
            lbl = QLabel(text.upper())
            lbl.setObjectName("dim")
            f = lbl.font()
            f.setPointSizeF(7.0)
            lbl.setFont(f)
            lbl.setFixedWidth(width)
            head.addWidget(lbl)
        head.addStretch(1)
        al.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        self.rows_layout = QVBoxLayout(inner)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(1)
        self.rows_layout.addStretch(1)
        scroll.setWidget(inner)
        al.addWidget(scroll)
        outer.addWidget(abox, 1)

        # ---------------- actions
        actions = QHBoxLayout()
        self.btn_recenter = QPushButton("Recenter now")
        self.btn_recenter.setObjectName("primary")
        self.btn_recenter.clicked.connect(self._recenter)
        actions.addWidget(self.btn_recenter)

        self.btn_save = QPushButton("Save to profile")
        self.btn_save.setToolTip("Write the deadzones, curves and inversions above into the YAML")
        self.btn_save.clicked.connect(self._save)
        actions.addWidget(self.btn_save)

        self.btn_revert = QPushButton("Revert")
        self.btn_revert.clicked.connect(self.rebuild)
        actions.addWidget(self.btn_revert)

        self.status = QLabel("")
        self.status.setObjectName("pill")
        actions.addWidget(self.status)
        actions.addStretch(1)
        outer.addLayout(actions)

        self.rebuild()

    # ------------------------------------------------------------------ actions

    def rebuild(self) -> None:
        """(Re)build the row list from the active profile."""
        while self.rows_layout.count() > 1:
            item = self.rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.rows = []

        prof = self.engine.profile
        maps = list(prof.axes)
        for m in prof.modes:
            maps.extend(m.axes)

        for amap in maps:
            row = AxisRow(amap, self.engine, self.window, self._dirty)
            self.rows.append(row)
            self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)

        if not maps:
            self.rows_layout.insertWidget(0, QLabel("this profile maps no axes"))
        self._set_status(f"{len(maps)} axes", "pill")

    def _dirty(self) -> None:
        self._set_status("unsaved changes", "pillWarn")

    def _set_status(self, text: str, kind: str) -> None:
        self.status.setText(text)
        self.status.setObjectName(kind)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _response_changed(self) -> None:
        sens = self.sens.value() / 100.0
        smooth = self.smooth.value() / 100.0
        self.lbl_sens.setText(f"{sens:.1f}")
        self.lbl_smooth.setText(f"{smooth:.1f}")
        self.engine.set_response(sensitivity=sens, smoothing=smooth)
        self._set_status("saved", "pillOk")

    def _recenter(self) -> None:
        self.engine.recenter()
        self._set_status("learning neutral pose — stand still", "pillWarn")

    def _save(self) -> None:
        path = self.window.current_profile_path()
        if path is None:
            self._set_status("no profile loaded", "pillErr")
            return
        try:
            self.engine.profile.save(path)
        except Exception as exc:
            self._set_status(f"save failed: {exc}", "pillErr")
            return
        self._set_status(f"saved {path.name}", "pillOk")
        self.window.flash(f"Tuning saved to {path.name}")

    # ------------------------------------------------------------------ tick

    def refresh(self, snap) -> None:
        for row in self.rows:
            row.refresh(snap)
        if snap.centering:
            self._set_status("learning neutral pose…", "pillWarn")


class TuningGate(QFrame):
    """Placeholder shown when no profile axes are editable."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("Nothing to tune.")
        label.setObjectName("dim")
        layout.addWidget(label)
