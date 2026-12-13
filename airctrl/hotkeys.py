"""Global hotkeys via RegisterHotKey (no external dependency, works over games).

RegisterHotKey is used instead of a keyboard hook: hooks get flagged by anti-cheat and
break in exclusive-fullscreen games, while a registered hotkey is a normal OS message.
F10 is the default panic because almost no game binds it.
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes as wt
import threading

_user32 = ctypes.WinDLL("user32", use_last_error=True)

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN = 0x0001, 0x0002, 0x0004, 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

VK = {
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    "pause": 0x13, "insert": 0x2D, "home": 0x24, "end": 0x23,
}


def parse_hotkey(text: str) -> tuple[int, int]:
    """'ctrl+alt+f10' → (modifiers, vk)."""
    mods = 0
    key = ""
    for part in text.lower().split("+"):
        part = part.strip()
        if part in ("alt",):
            mods |= MOD_ALT
        elif part in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif part in ("shift",):
            mods |= MOD_SHIFT
        elif part in ("win", "super"):
            mods |= MOD_WIN
        else:
            key = part
    vk = VK.get(key, VK["f10"])
    return mods | MOD_NOREPEAT, vk


_MODIFIER_KEYS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}


class HotkeyThread(threading.Thread):
    """Message-pump thread holding one or more hotkeys."""

    def __init__(self, bindings: dict[str, str], callbacks: dict[str, callable]):
        super().__init__(name="hotkeys", daemon=True)
        self.bindings = bindings
        self.callbacks = callbacks
        self._stop = threading.Event()
        self._ids: dict[int, str] = {}

    def run(self) -> None:
        # A dead hotkey thread must never take the app down with it: worst case the
        # panic key stops working, and the UI still has a panic button.
        with contextlib.suppress(Exception):
            self._pump()

    def _pump(self) -> None:
        # Thread-local message queue.
        msg = wt.MSG()
        _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        for i, (name, combo) in enumerate(self.bindings.items(), start=1):
            mods, vk = parse_hotkey(combo)
            if _user32.RegisterHotKey(None, i, mods, vk):
                self._ids[i] = name

        while not self._stop.is_set():
            if _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                if msg.message == WM_HOTKEY:
                    name = self._ids.get(int(msg.wParam))
                    cb = self.callbacks.get(name or "")
                    if cb:
                        with contextlib.suppress(Exception):
                            cb()
            else:
                threading.Event().wait(0.01)

        for hk_id in self._ids:
            _user32.UnregisterHotKey(None, hk_id)

    def stop(self) -> None:
        self._stop.set()


def register(bindings: dict[str, str], callbacks: dict[str, callable]) -> HotkeyThread:
    t = HotkeyThread(bindings, callbacks)
    t.start()
    return t
