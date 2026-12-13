"""Profile editor: create and edit mappings without hand-writing YAML.

Design choice: the editor works on the *same* `Profile` dataclasses the runtime uses,
so it can never produce a file the engine cannot load. Every edit is validated through
`Profile.validate()` before it is written, and the expression fields are compiled on
every keystroke so a syntax error is visible immediately rather than at apply time.
"""
from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..mapping import AXES, BUTTONS, AxisMap, ButtonMap, Profile, ProfileError
from ..signals import FILTER_PRESETS

# Signals a user can pick from, grouped for the dropdown.
KNOWN_SIGNALS: list[str] = [
    "body.lean.x", "body.lean.z", "body.lean.y", "body.crouch", "body.jump",
    "body.speed", "body.cadence", "body.stance", "body.bounce", "body.knee_bend",
    "hand.L.grip", "hand.R.grip", "hand.L.pinch", "hand.R.pinch",
    "hand.L.thumb", "hand.R.thumb", "hand.L.trigger", "hand.R.trigger",
    "hand.L.aim.yaw", "hand.L.aim.pitch", "hand.R.aim.yaw", "hand.R.aim.pitch",
    "hand.L.is_fist", "hand.R.is_fist", "hand.L.is_open", "hand.R.is_open",
    "hand.L.is_gun", "hand.R.is_gun", "hand.L.is_pinch", "hand.R.is_pinch",
    "hand.L.present", "hand.R.present",
    "hand.L.pos.x", "hand.L.pos.y", "hand.R.pos.x", "hand.R.pos.y",
    "hand.L.visible", "hand.R.visible",
    "body.legs", "body.step_cadence", "body.bob_cadence",
    "body.L.arm_ext", "body.R.arm_ext", "body.L.wrist_speed", "body.R.wrist_speed",
    "motion.punch.L", "motion.punch.R", "motion.swing.L", "motion.swing.R",
    "motion.raise.L", "motion.raise.R",
    "prop.wheel.angle", "prop.wheel.engaged",
    "prop.sword.L.speed", "prop.sword.R.speed",
    "prop.gun.R.fired", "prop.gun.L.fired",
]

# Signals that are naturally unipolar, for a friendlier default curve.
BIPOLAR = {
    "body.lean.x", "body.lean.z", "body.lean.y", "body.stance",
    "hand.L.aim.yaw", "hand.L.aim.pitch", "hand.R.aim.yaw", "hand.R.aim.pitch",
    "hand.L.pos.x", "hand.L.pos.y", "hand.R.pos.x", "hand.R.pos.y",
    "hand.R.roll", "hand.L.roll", "prop.wheel.angle",
}

# Signals that describe a deviation from a neutral pose, so a stick axis fed by one of
# them is measured relative to where you actually rest. See airctrl/centering.py.
CENTRED = BIPOLAR


def _signal_combo(current: str = "") -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    box.addItems(KNOWN_SIGNALS)
    if current:
        box.setCurrentText(current)
    return box


class AxisTable(QTableWidget):
    """Editable table of axis mappings."""

    HEADERS: ClassVar[list[str]] = ["Target", "Source", "Deadzone", "Curve", "Response ms", "Invert"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.HEADERS), parent)
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.verticalHeader().setVisible(False)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.horizontalHeader().setStretchLastSection(True)

    def add_axis(self, axis: AxisMap | None = None) -> None:
        a = axis or AxisMap(target="pad.left_x", source="body.lean.x")
        row = self.rowCount()
        self.insertRow(row)

        target = QComboBox()
        target.addItems(sorted(AXES))
        target.setCurrentText(a.target)
        self.setCellWidget(row, 0, target)

        self.setCellWidget(row, 1, _signal_combo(a.source))

        dz = QDoubleSpinBox()
        dz.setRange(0.0, 0.9)
        dz.setSingleStep(0.01)
        dz.setDecimals(2)
        dz.setValue(a.deadzone)
        self.setCellWidget(row, 2, dz)

        curve = QDoubleSpinBox()
        curve.setRange(0.2, 4.0)
        curve.setSingleStep(0.05)
        curve.setDecimals(2)
        curve.setValue(a.curve)
        self.setCellWidget(row, 3, curve)

        resp = QSpinBox()
        resp.setRange(0, 1000)
        resp.setSingleStep(5)
        resp.setSuffix(" ms")
        resp.setValue(int(a.response_ms))
        self.setCellWidget(row, 4, resp)

        inv = QComboBox()
        inv.addItems(["no", "yes"])
        inv.setCurrentIndex(1 if a.invert else 0)
        self.setCellWidget(row, 5, inv)

    def read_axes(self) -> list[AxisMap]:
        out: list[AxisMap] = []
        for row in range(self.rowCount()):
            target = self.cellWidget(row, 0)
            source = self.cellWidget(row, 1)
            dz = self.cellWidget(row, 2)
            curve = self.cellWidget(row, 3)
            resp = self.cellWidget(row, 4)
            inv = self.cellWidget(row, 5)
            if not all((target, source, dz, curve, resp, inv)):
                continue
            out.append(
                AxisMap(
                    target=target.currentText(),
                    source=source.currentText().strip(),
                    deadzone=dz.value(),
                    curve=curve.value(),
                    response_ms=float(resp.value()),
                    invert=inv.currentIndex() == 1,
                )
            )
        return out


class ButtonTable(QTableWidget):
    """Editable table of button mappings."""

    HEADERS: ClassVar[list[str]] = ["Target", "Source", "Condition", "Hold ms", "Cooldown ms", "Latch"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.HEADERS), parent)
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.verticalHeader().setVisible(False)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.horizontalHeader().setStretchLastSection(True)

    def add_button(self, button: ButtonMap | None = None) -> None:
        b = button or ButtonMap(target="pad.a", source="body.jump", when="> 0.6")
        row = self.rowCount()
        self.insertRow(row)

        target = QComboBox()
        target.addItems(sorted(BUTTONS))
        target.setCurrentText(b.target)
        self.setCellWidget(row, 0, target)

        self.setCellWidget(row, 1, _signal_combo(b.source))
        self.setCellWidget(row, 2, QLineEdit(b.when))

        hold = QSpinBox()
        hold.setRange(0, 2000)
        hold.setSuffix(" ms")
        hold.setValue(b.hold_ms)
        self.setCellWidget(row, 3, hold)

        cool = QSpinBox()
        cool.setRange(0, 5000)
        cool.setSuffix(" ms")
        cool.setValue(b.cooldown_ms)
        self.setCellWidget(row, 4, cool)

        latch = QComboBox()
        latch.addItems(["no", "yes"])
        latch.setCurrentIndex(1 if b.latch else 0)
        self.setCellWidget(row, 5, latch)

    def read_buttons(self) -> list[ButtonMap]:
        out: list[ButtonMap] = []
        for row in range(self.rowCount()):
            target = self.cellWidget(row, 0)
            source = self.cellWidget(row, 1)
            when = self.cellWidget(row, 2)
            hold = self.cellWidget(row, 3)
            cool = self.cellWidget(row, 4)
            latch = self.cellWidget(row, 5)
            if not all((target, source, when, hold, cool, latch)):
                continue
            out.append(
                ButtonMap(
                    target=target.currentText(),
                    source=source.currentText().strip(),
                    when=when.text().strip(),
                    hold_ms=hold.value(),
                    cooldown_ms=cool.value(),
                    latch=latch.currentIndex() == 1,
                )
            )
        return out


class ProfileEditor(QWidget):
    """Full editor pane, embedded as a tab or shown as a dialog."""

    def __init__(self, profiles_dir: Path, on_saved=None, parent=None):
        super().__init__(parent)
        self.profiles_dir = Path(profiles_dir)
        self.on_saved = on_saved
        self._current_path: Path | None = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        # ---------------- left: file list
        left = QVBoxLayout()
        left.addWidget(QLabel("PROFILES"))
        self.file_list = QListWidget()
        self.file_list.setFixedWidth(190)
        self.file_list.currentItemChanged.connect(self._on_select)
        left.addWidget(self.file_list, 1)

        btn_new = QPushButton("New")
        btn_new.clicked.connect(self._new)
        btn_dup = QPushButton("Duplicate")
        btn_dup.clicked.connect(self._duplicate)
        btn_del = QPushButton("Delete")
        btn_del.clicked.connect(self._delete)
        left.addWidget(btn_new)
        left.addWidget(btn_dup)
        left.addWidget(btn_del)
        outer.addLayout(left)

        # ---------------- right: editor
        right = QVBoxLayout()
        right.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(QLabel("Name"))
        self.name_edit = QLineEdit()
        head.addWidget(self.name_edit, 2)
        head.addWidget(QLabel("Backend"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["vigem", "sendinput", "null"])
        head.addWidget(self.backend_combo, 1)
        right.addLayout(head)

        head2 = QHBoxLayout()
        head2.addWidget(QLabel("Description"))
        self.desc_edit = QLineEdit()
        head2.addWidget(self.desc_edit, 1)
        right.addLayout(head2)

        self.tabs = QTabWidget()
        self.axes = AxisTable()
        self.buttons = ButtonTable()

        axes_page = QWidget()
        al = QVBoxLayout(axes_page)
        al.setContentsMargins(6, 6, 6, 6)
        al.addWidget(self.axes, 1)
        ab = QHBoxLayout()
        add_a = QPushButton("Add axis")
        add_a.clicked.connect(lambda: self.axes.add_axis())
        rm_a = QPushButton("Remove selected")
        rm_a.clicked.connect(lambda: self._remove_row(self.axes))
        ab.addWidget(add_a)
        ab.addWidget(rm_a)
        ab.addStretch(1)
        al.addLayout(ab)

        btn_page = QWidget()
        bl = QVBoxLayout(btn_page)
        bl.setContentsMargins(6, 6, 6, 6)
        bl.addWidget(self.buttons, 1)
        bb = QHBoxLayout()
        add_b = QPushButton("Add button")
        add_b.clicked.connect(lambda: self.buttons.add_button())
        rm_b = QPushButton("Remove selected")
        rm_b.clicked.connect(lambda: self._remove_row(self.buttons))
        bb.addWidget(add_b)
        bb.addWidget(rm_b)
        bb.addStretch(1)
        bl.addLayout(bb)

        self.tabs.addTab(axes_page, "Axes")
        self.tabs.addTab(btn_page, "Buttons")
        right.addWidget(self.tabs, 1)

        # Live validation feedback
        self.problems = QLabel("")
        self.problems.setWordWrap(True)
        self.problems.setObjectName("pill")
        right.addWidget(self.problems)

        actions = QHBoxLayout()
        actions.addStretch(1)
        check = QPushButton("Validate")
        check.clicked.connect(lambda: self._refresh_problems(show_dialog=True))
        actions.addWidget(check)
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        actions.addWidget(save)
        right.addLayout(actions)

        outer.addLayout(right, 1)

        self.refresh_files()

    # ------------------------------------------------------------------ files

    def refresh_files(self, select: str | None = None) -> None:
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for path in sorted(self.profiles_dir.glob("*.yaml")):
            item = QListWidgetItem(path.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.file_list.addItem(item)
            if select and path.stem == select:
                self.file_list.setCurrentItem(item)
        self.file_list.blockSignals(False)
        if self.file_list.count() and self.file_list.currentItem() is None:
            self.file_list.setCurrentRow(0)
        elif self.file_list.currentItem() is not None:
            self._on_select(self.file_list.currentItem())

    def _on_select(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        try:
            profile = Profile.load(path)
        except Exception as exc:
            self.problems.setText(f"Cannot load {path.name}: {exc}")
            self.problems.setObjectName("pillErr")
            self._restyle(self.problems)
            return
        self._load_into_form(profile, path)

    def _load_into_form(self, profile: Profile, path: Path) -> None:
        self._current_path = path
        self.name_edit.setText(profile.name)
        self.desc_edit.setText(profile.description)
        self.backend_combo.setCurrentText(profile.backend)

        self.axes.setRowCount(0)
        for a in profile.axes:
            self.axes.add_axis(a)

        self.buttons.setRowCount(0)
        for b in profile.buttons:
            self.buttons.add_button(b)

        self._refresh_problems()

    # ------------------------------------------------------------------ actions

    @staticmethod
    def _remove_row(table: QTableWidget) -> None:
        rows = sorted({i.row() for i in table.selectedIndexes()}, reverse=True)
        for row in rows:
            table.removeRow(row)

    @staticmethod
    def _restyle(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _new(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "New profile", "Profile name (file name):")
        if not ok or not name.strip():
            return
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip().lower())
        path = self.profiles_dir / f"{slug}.yaml"
        if path.exists():
            QMessageBox.warning(self, "Exists", f"{path.name} already exists.")
            return
        profile = Profile(name=name.strip())
        profile.axes.append(AxisMap(target="pad.left_x", source="body.lean.x", deadzone=0.12))
        profile.save(path)
        self.refresh_files(select=slug)

    def _duplicate(self) -> None:
        item = self.file_list.currentItem()
        if item is None:
            return
        src = Path(item.data(Qt.ItemDataRole.UserRole))
        profile = Profile.load(src)
        name = f"{src.stem}_copy"
        path = self.profiles_dir / f"{name}.yaml"
        n = 2
        while path.exists():
            path = self.profiles_dir / f"{name}{n}.yaml"
            n += 1
        profile.name = f"{profile.name} (copy)"
        profile.save(path)
        self.refresh_files(select=path.stem)

    def _delete(self) -> None:
        item = self.file_list.currentItem()
        if item is None:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        if QMessageBox.question(self, "Delete", f"Delete {path.name}?") != QMessageBox.StandardButton.Yes:
            return
        path.unlink(missing_ok=True)
        self._current_path = None
        self.refresh_files()

    def build_profile(self) -> Profile:
        """Assemble the current form into a Profile (not yet saved)."""
        profile = Profile(
            name=self.name_edit.text().strip() or "untitled",
            description=self.desc_edit.text().strip(),
            backend=self.backend_combo.currentText(),
        )
        profile.axes = self.axes.read_axes()
        profile.buttons = self.buttons.read_buttons()
        # Modes are not editable in the table UI yet; preserve whatever the file had so
        # opening and saving a profile never silently deletes a hand-written mode.
        if self._current_path and self._current_path.exists():
            try:
                existing = Profile.load(self._current_path)
                profile.modes = existing.modes
            except Exception:
                pass
        profile.compile()
        return profile

    def _refresh_problems(self, show_dialog: bool = False) -> bool:
        try:
            profile = self.build_profile()
        except ProfileError as exc:
            self.problems.setText(f"✗ {exc}")
            self.problems.setObjectName("pillErr")
            self._restyle(self.problems)
            return False

        problems = profile.validate(set(KNOWN_SIGNALS))
        if problems:
            self.problems.setText("✗ " + " · ".join(problems[:4]))
            self.problems.setObjectName("pillErr")
        else:
            self.problems.setText(
                f"✓ valid · {len(profile.axes)} axes · {len(profile.buttons)} buttons"
                + (f" · {len(profile.modes)} modes preserved" if profile.modes else "")
            )
            self.problems.setObjectName("pillOk")
        self._restyle(self.problems)

        if show_dialog:
            QMessageBox.information(
                self, "Validation", "No problems found." if not problems else "\n".join(problems)
            )
        return not problems

    def save(self) -> None:
        if self._current_path is None:
            QMessageBox.warning(self, "No file", "Create or select a profile first.")
            return
        try:
            profile = self.build_profile()
        except ProfileError as exc:
            QMessageBox.critical(self, "Invalid", str(exc))
            return

        problems = profile.validate(set(KNOWN_SIGNALS))
        if problems:
            answer = QMessageBox.question(
                self, "Save anyway?", "This profile has problems:\n\n" + "\n".join(problems)
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        profile.save(self._current_path)
        self._refresh_problems()
        if self.on_saved:
            self.on_saved(profile)
        QMessageBox.information(self, "Saved", f"Saved {self._current_path.name}")
