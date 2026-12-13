"""Click-through always-on-top HUD, for drawing over a game.

Implementation notes that matter:

* ``WS_EX_TRANSPARENT`` makes the window click-through; ``WS_EX_LAYERED`` plus
  ``WA_TranslucentBackground`` makes it genuinely see-through rather than a black box.
* ``WS_EX_NOACTIVATE`` stops it stealing focus from the game every time it redraws.
* ``SetWindowPos`` with ``HWND_TOPMOST`` on every show is required because some games
  re-order windows when they gain focus.
* ``Qt.WindowTransparentForInput`` alone is not enough on Windows for a fullscreen
  overlay; the native flags are what actually work.

This only works over **borderless windowed** games. Exclusive fullscreen owns the
display and no overlay can draw over it — that is a Windows limitation, not ours.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetWindowLongW.restype = ctypes.c_long
_user32.SetWindowLongW.restype = ctypes.c_long

ACCENT = QColor("#4f93c4")
DIM = QColor("#0e1013")


class HudOverlay(QWidget):
    """A transparent, click-through panel showing pad state and active modes."""

    def __init__(self, position: str = "bottom-left", scale: float = 1.0):
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.scale = scale
        self.position = position
        self.enabled = True
        self.pad = None
        self.modes: set[str] = set()
        self.fps = 0.0
        self.latency = 0.0
        self.stats_shown = True
        self._make_click_through()
        self._resize_to_screen()

    # ------------------------------------------------------------------ native

    def _make_click_through(self) -> None:
        hwnd = int(self.winId())
        ex = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        _user32.SetWindowLongW(
            hwnd,
            GWL_EXSTYLE,
            ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        )

    def _resize_to_screen(self) -> None:
        screen = self.screen() or self.screen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        w = int(300 * self.scale)
        h = int(120 * self.scale)
        x = geo.left() + 24
        y = geo.bottom() - h - 24
        if self.position == "bottom-right":
            x = geo.right() - w - 24
        elif self.position == "top-left":
            y = geo.top() + 24
        elif self.position == "top-right":
            x = geo.right() - w - 24
            y = geo.top() + 24
        self.setGeometry(x, y, w, h)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._make_click_through()
        hwnd = int(self.winId())
        _user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    # ------------------------------------------------------------------ api

    def update_state(self, pad, modes: set[str], fps: float, latency: float) -> None:
        self.pad = pad
        self.modes = modes
        self.fps = fps
        self.latency = latency
        self.update()

    # ------------------------------------------------------------------ paint

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = self.scale
        w, h = self.width(), self.height()

        # Panel
        p.setPen(QPen(QColor(255, 255, 255, 22), 1))
        p.setBrush(QColor(10, 13, 17, 150))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 9 * s, 9 * s)

        # Header
        f = QFont(self.font())
        f.setPointSizeF(7.5 * s)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(160, 176, 192))
        p.drawText(QRectF(11 * s, 6 * s, 120 * s, 14 * s), int(Qt.AlignmentFlag.AlignLeft), "AIRCTRL")

        lat_col = QColor("#7ee0a0") if self.latency < 60 else QColor("#e0b45c") if self.latency < 100 else QColor("#e88a8a")
        if self.stats_shown:
            p.setPen(QColor(110, 122, 135))
            p.drawText(
                QRectF(w - 110 * s, 6 * s, 100 * s, 14 * s),
                int(Qt.AlignmentFlag.AlignRight),
                f"{self.fps:.0f} fps   {self.latency:.0f} ms",
            )
            p.setPen(lat_col)

        pad = self.pad
        if pad is None:
            p.setPen(QColor(120, 132, 145))
            p.drawText(QRectF(11 * s, 24 * s, w - 22 * s, 16 * s), int(Qt.AlignmentFlag.AlignLeft), "no input")
            return

        # Stick bars
        def bar(y: float, label: str, value: float, bipolar: bool) -> None:
            bar_x = 42 * s
            bar_w = w - bar_x - 46 * s
            p.setPen(QColor(120, 132, 145))
            f2 = QFont(self.font())
            f2.setPointSizeF(7.0 * s)
            p.setFont(f2)
            p.drawText(QRectF(11 * s, y - 1 * s, 30 * s, 12 * s), int(Qt.AlignmentFlag.AlignLeft), label)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 18))
            p.drawRoundedRect(QRectF(bar_x, y + 2 * s, bar_w, 5 * s), 2.5 * s, 2.5 * s)
            p.setBrush(ACCENT)
            if bipolar:
                mid = bar_x + bar_w / 2
                span = (bar_w / 2) * max(-1.0, min(1.0, value))
                p.drawRoundedRect(QRectF(min(mid, mid + span), y + 2 * s, abs(span), 5 * s), 2.5 * s, 2.5 * s)
            else:
                p.drawRoundedRect(QRectF(bar_x, y + 2 * s, bar_w * max(0.0, min(1.0, value)), 5 * s), 2.5 * s, 2.5 * s)
            p.setPen(QColor(140, 152, 165))
            p.drawText(
                QRectF(w - 44 * s, y - 1 * s, 33 * s, 12 * s),
                int(Qt.AlignmentFlag.AlignRight),
                f"{value:+.2f}" if bipolar else f"{value:.2f}",
            )

        bar(24 * s, "MOVE", pad.left_x if abs(pad.left_x) > abs(pad.left_y) else -pad.left_y, True)
        bar(41 * s, "LOOK", pad.right_x if abs(pad.right_x) > abs(pad.right_y) else -pad.right_y, True)
        bar(58 * s, "FIRE", pad.rt, False)

        # Active modes + buttons
        y = 79 * s
        if self.modes:
            p.setPen(QColor("#7ec8f0"))
            f3 = QFont(self.font())
            f3.setPointSizeF(7.2 * s)
            f3.setBold(True)
            p.setFont(f3)
            p.drawText(
                QRectF(11 * s, y, w - 22 * s, 13 * s),
                int(Qt.AlignmentFlag.AlignLeft),
                "◆ " + " · ".join(sorted(self.modes)).upper(),
            )
            y += 15 * s

        if pad.buttons:
            p.setPen(QColor(150, 165, 180))
            f4 = QFont(self.font())
            f4.setPointSizeF(7.0 * s)
            p.setFont(f4)
            labels = "  ".join(sorted(b.replace("pad.", "").upper() for b in pad.buttons))
            p.drawText(QRectF(11 * s, y, w - 22 * s, 13 * s), int(Qt.AlignmentFlag.AlignLeft), labels)


class OverlayController:
    """Owns the overlay and its refresh timer."""

    def __init__(self, enabled: bool = False, position: str = "bottom-left"):
        self.overlay: HudOverlay | None = None
        self.enabled = enabled
        self.position = position
        self._timer: QTimer | None = None

    def attach(self, engine) -> None:
        if not self.enabled:
            return
        self.overlay = HudOverlay(self.position)
        self.overlay.show()
        self._timer = QTimer()
        self._timer.timeout.connect(lambda: self._tick(engine))
        self._timer.start(66)

    def _tick(self, engine) -> None:
        if self.overlay is None:
            return
        snap = engine.snapshot()
        self.overlay.update_state(snap.pad, snap.active_modes, snap.capture_fps, snap.latency_ms)

    def toggle(self) -> bool:
        if self.overlay is None:
            return False
        visible = not self.overlay.isVisible()
        self.overlay.setVisible(visible)
        return visible

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None
