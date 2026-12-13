"""Reusable widgets: signal bars, virtual pad visualiser, live sparkline."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

ACCENT = QColor("#4f93c4")
ACCENT_DIM = QColor("#2b4a63")
GOOD = QColor("#57c98a")
WARN = QColor("#e0b45c")
BAD = QColor("#d9605f")
BG = QColor("#12151a")
GRID = QColor("#1e242c")
TEXT_DIM = QColor("#6f7a87")


class SignalBar(QWidget):
    """A horizontal bar showing one signal's value and confidence.

    Bipolar signals (-1..1) grow from the centre; unipolar (0..1) grow from the left.
    Confidence renders as background saturation, so a low-confidence signal is visibly
    washed out rather than silently wrong.
    """

    def __init__(self, label: str, bipolar: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.label = label
        self.bipolar = bipolar
        self.value = 0.0
        self.conf = 1.0
        self.setFixedHeight(22)
        self.setMinimumWidth(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, value: float, conf: float = 1.0) -> None:
        if abs(value - self.value) < 0.004 and abs(conf - self.conf) < 0.01:
            return
        self.value = value
        self.conf = conf
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        label_w = 108
        bar_x = label_w
        bar_w = max(10, w - label_w - 44)
        bar_y = h * 0.5 - 3
        bar_h = 6

        p.setPen(QColor("#8792a1"))
        f = QFont(self.font())
        f.setPointSizeF(8.6)
        p.setFont(f)
        p.drawText(QRectF(0, 0, label_w - 6, h), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.label)

        # Track
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1a2027"))
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 3, 3)

        # Fill
        alpha = int(90 + 165 * max(0.0, min(1.0, self.conf)))
        if self.bipolar:
            mid = bar_x + bar_w / 2
            span = (bar_w / 2) * max(-1.0, min(1.0, self.value))
            rect = QRectF(min(mid, mid + span), bar_y, abs(span), bar_h)
        else:
            span = bar_w * max(0.0, min(1.0, self.value))
            rect = QRectF(bar_x, bar_y, span, bar_h)

        col = QColor(ACCENT)
        col.setAlpha(alpha)
        p.setBrush(col)
        p.drawRoundedRect(rect, 3, 3)

        if self.bipolar:
            p.setPen(QPen(QColor("#2b3540"), 1))
            p.drawLine(int(bar_x + bar_w / 2), int(bar_y - 2), int(bar_x + bar_w / 2), int(bar_y + bar_h + 2))

        p.setPen(QColor("#7f8b99"))
        p.drawText(
            QRectF(w - 42, 0, 42, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            f"{self.value:+.2f}" if self.bipolar else f"{self.value:.2f}",
        )


class PadView(QWidget):
    """Live visualisation of the virtual Xbox pad — the closed-loop proof, on screen.

    Drawn in a fixed 16:9 logical space and letterboxed into whatever size the widget
    gets. Drawing directly in widget pixels was the first attempt and it produced a
    controller stretched like a pancake with overlapping buttons.
    """

    LOGICAL_W = 320.0
    LOGICAL_H = 180.0

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.pad = None
        self.os_pad: dict | None = None
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pad(self, pad, os_pad: dict | None = None) -> None:
        self.pad = pad
        self.os_pad = os_pad
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Letterbox the logical canvas.
        scale = min(self.width() / self.LOGICAL_W, (self.height() - 16) / self.LOGICAL_H)
        scale = max(0.2, scale)
        ox = (self.width() - self.LOGICAL_W * scale) / 2
        oy = 4.0

        p.save()
        p.translate(ox, oy)
        p.scale(scale, scale)
        self._draw(p)
        p.restore()

        # OS readback outside the scaled canvas so text stays crisp.
        p.setPen(TEXT_DIM)
        f = QFont(self.font())
        f.setPointSizeF(7.4)
        p.setFont(f)
        if self.os_pad:
            text = (
                f"OS sees   LX {self.os_pad['lx']:+.2f}   LY {self.os_pad['ly']:+.2f}   "
                f"RX {self.os_pad['rx']:+.2f}   RY {self.os_pad['ry']:+.2f}   "
                f"LT {self.os_pad['lt']:.2f}   RT {self.os_pad['rt']:.2f}"
            )
        else:
            text = "OS sees   no pad connected"
        p.drawText(
            QRectF(0, self.height() - 15, self.width(), 14),
            int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom),
            text,
        )

    # ---------------------------------------------------------------- drawing

    def _draw(self, p: QPainter) -> None:
        W, H = self.LOGICAL_W, self.LOGICAL_H
        lt = getattr(self.pad, "lt", 0.0) if self.pad else 0.0
        rt = getattr(self.pad, "rt", 0.0) if self.pad else 0.0
        lx = getattr(self.pad, "left_x", 0.0) if self.pad else 0.0
        ly = getattr(self.pad, "left_y", 0.0) if self.pad else 0.0
        rx = getattr(self.pad, "right_x", 0.0) if self.pad else 0.0
        ry = getattr(self.pad, "right_y", 0.0) if self.pad else 0.0
        buttons = getattr(self.pad, "buttons", set()) if self.pad else set()

        # --- body: two grips + a connecting bar, drawn as one path
        body = QRectF(28, 46, W - 56, 76)
        p.setPen(QPen(QColor("#28313c"), 1.4))
        p.setBrush(QColor("#151a20"))
        p.drawRoundedRect(body, 30, 30)

        # --- triggers (top edges)
        for x, val, label in ((body.left() + 16, lt, "LT"), (body.right() - 52, rt, "RT")):
            track = QRectF(x, body.top() - 11, 36, 4.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#1c2229"))
            p.drawRoundedRect(track, 2.2, 2.2)
            if val > 0.02:
                p.setBrush(ACCENT)
                p.drawRoundedRect(QRectF(track.left(), track.top(), track.width() * min(1.0, val), track.height()), 2.2, 2.2)
            p.setPen(TEXT_DIM)
            f = QFont(self.font())
            f.setPointSizeF(6.5)
            p.setFont(f)
            p.drawText(QRectF(x - 4, track.top() - 11, 44, 10), int(Qt.AlignmentFlag.AlignCenter), label)

        # --- bumpers (just under the triggers)
        for target, r in (("pad.lb", QRectF(body.left() + 14, body.top() + 2, 40, 7)),
                          ("pad.rb", QRectF(body.right() - 54, body.top() + 2, 40, 7))):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ACCENT if target in buttons else QColor("#1c2229"))
            p.drawRoundedRect(r, 3.4, 3.4)

        # --- sticks
        stick_r = 15.0
        left_c = QPointF(body.left() + 46, body.center().y() + 2)
        right_c = QPointF(body.right() - 46, body.center().y() + 2)
        for centre, ax, ay in ((left_c, lx, ly), (right_c, rx, ry)):
            p.setPen(QPen(QColor("#2b3540"), 1))
            p.setBrush(QColor("#0f1216"))
            p.drawEllipse(centre, stick_r, stick_r)
            knob = QPointF(centre.x() + ax * stick_r * 0.55, centre.y() + ay * stick_r * 0.55)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ACCENT if (abs(ax) + abs(ay)) > 0.02 else QColor("#2e3a46"))
            p.drawEllipse(knob, stick_r * 0.44, stick_r * 0.44)

        # --- face buttons, clustered around a centre point right of the right stick
        r = 5.6
        bc = QPointF(right_c.x() + 34, right_c.y())
        for target, (dx, dy, label) in {
            "pad.y": (0, -1, "Y"), "pad.a": (0, 1, "A"),
            "pad.x": (-1, 0, "X"), "pad.b": (1, 0, "B"),
        }.items():
            c = QPointF(bc.x() + dx * r * 2.15, bc.y() + dy * r * 2.15)
            active = target in buttons
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ACCENT if active else QColor("#1c2229"))
            p.drawEllipse(c, r, r)
            p.setPen(QColor("#0b0d10") if active else TEXT_DIM)
            f = QFont(self.font())
            f.setPointSizeF(5.8)
            f.setBold(active)
            p.setFont(f)
            p.drawText(QRectF(c.x() - r, c.y() - r, r * 2, r * 2), int(Qt.AlignmentFlag.AlignCenter), label)

        # --- dpad, left of the left stick
        dc = QPointF(left_c.x() - 34, left_c.y())
        for target, (dx, dy) in {
            "pad.dpad_up": (0, -1), "pad.dpad_down": (0, 1),
            "pad.dpad_left": (-1, 0), "pad.dpad_right": (1, 0),
        }.items():
            active = target in buttons
            p.setBrush(ACCENT if active else QColor("#1c2229"))
            p.setPen(Qt.PenStyle.NoPen)
            size = 6.4
            p.drawRoundedRect(
                QRectF(dc.x() + dx * 7.2 - size / 2, dc.y() + dy * 7.2 - size / 2, size, size), 1.8, 1.8
            )


class Sparkline(QWidget):
    """Scrolling trace of one or more series, used for the latency/signal monitor."""

    def __init__(self, series: list[tuple[str, QColor]] | None = None, points: int = 180, parent=None):
        super().__init__(parent)
        self.series = series or [("value", ACCENT)]
        self.buf: dict[str, deque[float]] = {name: deque(maxlen=points) for name, _ in self.series}
        self.points = points
        self.bipolar = False
        self.setMinimumHeight(70)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(50)

    def push(self, **values: float) -> None:
        for name, val in values.items():
            if name in self.buf:
                self.buf[name].append(val)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, BG)

        p.setPen(QPen(GRID, 1))
        for i in range(1, 4):
            y = h * i / 4
            p.drawLine(0, int(y), w, int(y))

        for name, colour in self.series:
            data = list(self.buf[name])
            if len(data) < 2:
                continue
            path = QPainterPath()
            for i, v in enumerate(data):
                x = w * i / (self.points - 1)
                if self.bipolar:
                    y = h * 0.5 - (max(-1.0, min(1.0, v)) * h * 0.45)
                else:
                    y = h - (max(0.0, min(1.0, v)) * h * 0.94) - 2
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            pen = QPen(colour, 1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)


class ConfidenceDot(QWidget):
    """Tiny indicator: green/amber/red for tracking quality."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = 0.0
        self.setFixedSize(10, 10)

    def set_state(self, value: float) -> None:
        if abs(value - self.state) > 0.05:
            self.state = value
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = GOOD if self.state > 0.66 else WARN if self.state > 0.33 else BAD
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawEllipse(1, 1, 8, 8)
