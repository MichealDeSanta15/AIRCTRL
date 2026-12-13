"""Input backends: how a VirtualPad reaches Windows.

Three implementations behind one interface:

* ``ViGEmBackend``   — a real virtual Xbox 360 pad (analog sticks + triggers).
                       Best fidelity, needs the ViGEmBus driver.
* ``SendInputBackend`` — keyboard/mouse injection via ``ctypes``. No driver, works
                       everywhere, but no analog axes (pressed or not).
* ``NullBackend``     — records state, sends nothing. Used by tests and the Input Lab
                       right after ``panic()``.

`create_backend()` picks the best available automatically so the app never refuses
to start because a driver is missing.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time
from typing import ClassVar, Protocol

from .types import VirtualPad


class InputBackend(Protocol):
    name: str
    analog: bool

    def open(self) -> bool: ...
    def send(self, pad: VirtualPad) -> None: ...
    def neutral(self) -> None: ...
    def close(self) -> None: ...
    @property
    def status(self) -> str: ...


# --------------------------------------------------------------------- ViGEm

class ViGEmBackend:
    """Virtual Xbox 360 controller via vgamepad → ViGEmBus."""

    name = "vigem"
    analog = True

    _BUTTON_ATTR: ClassVar[dict[str, str]] = {
        "pad.a": "XUSB_GAMEPAD_A",
        "pad.b": "XUSB_GAMEPAD_B",
        "pad.x": "XUSB_GAMEPAD_X",
        "pad.y": "XUSB_GAMEPAD_Y",
        "pad.lb": "XUSB_GAMEPAD_LEFT_SHOULDER",
        "pad.rb": "XUSB_GAMEPAD_RIGHT_SHOULDER",
        "pad.back": "XUSB_GAMEPAD_BACK",
        "pad.start": "XUSB_GAMEPAD_START",
        "pad.ls": "XUSB_GAMEPAD_LEFT_THUMB",
        "pad.rs": "XUSB_GAMEPAD_RIGHT_THUMB",
        "pad.dpad_up": "XUSB_GAMEPAD_DPAD_UP",
        "pad.dpad_down": "XUSB_GAMEPAD_DPAD_DOWN",
        "pad.dpad_left": "XUSB_GAMEPAD_DPAD_LEFT",
        "pad.dpad_right": "XUSB_GAMEPAD_DPAD_RIGHT",
    }

    def __init__(self) -> None:
        self._pad = None
        self._status = "not opened"
        self._last: VirtualPad | None = None

    def open(self) -> bool:
        try:
            import vgamepad as vg
        except ImportError:
            self._status = "vgamepad not installed"
            return False
        try:
            self._pad = vg.VX360Gamepad()
            self._vg = vg
            self._status = "virtual Xbox 360 pad ready"
            return True
        except Exception as exc:
            self._status = f"ViGEmBus driver unavailable ({exc.__class__.__name__})"
            self._pad = None
            return False

    def send(self, pad: VirtualPad) -> None:
        if self._pad is None:
            return
        p = self._pad
        # vgamepad's API is x_value/y_value (not x/y) — passing x= raises TypeError,
        # which the engine would swallow, leaving the app silently doing nothing.
        p.left_joystick(x_value=_to_i16(pad.left_x), y_value=_to_i16(-pad.left_y))
        p.right_joystick(x_value=_to_i16(pad.right_x), y_value=_to_i16(-pad.right_y))
        p.left_trigger(value=_to_u8(pad.lt))
        p.right_trigger(value=_to_u8(pad.rt))

        for target, attr in self._BUTTON_ATTR.items():
            const = getattr(self._vg.XUSB_BUTTON, attr, None)
            if const is None:
                continue
            if target in pad.buttons:
                p.press_button(button=const)
            else:
                p.release_button(button=const)
        p.update()
        self._last = pad

    def neutral(self) -> None:
        self.send(VirtualPad())

    def close(self) -> None:
        if self._pad is not None:
            try:
                self.neutral()
                self._pad.reset()
                self._pad.update()
            except Exception:
                pass
            self._pad = None

    @property
    def status(self) -> str:
        return self._status


def _to_i16(v: float) -> int:
    return int(max(-32768, min(32767, round(v * 32767))))


def _to_u8(v: float) -> int:
    """Convert a trigger value to a byte.

    Deliberately does NOT use abs(). An earlier version did, which meant a negative
    value became a *fully depressed trigger* — so any pipeline bug upstream would turn
    "brake released" into "brake slammed". Negative input is clamped to 0 here as a
    second line of defence, because this is the last function before the driver.
    """
    return int(max(0, min(255, round(v * 255))))


# --------------------------------------------------------------------- SendInput

_user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MAPVK_VK_TO_VSC = 0


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ctypes.POINTER(wt.ULONG)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
        ("time", wt.DWORD), ("dwExtraInfo", ctypes.POINTER(wt.ULONG)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


_user32.SendInput.argtypes = (wt.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
_user32.SendInput.restype = wt.UINT

VK_CODES = {
    "W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44, "E": 0x45, "F": 0x46, "G": 0x47,
    "Q": 0x51, "R": 0x52, "T": 0x54, "Z": 0x5A, "X": 0x58, "C": 0x43, "V": 0x56,
    "SPACE": 0x20, "SHIFT": 0x10, "CTRL": 0x11, "ALT": 0x12, "TAB": 0x09,
    "ENTER": 0x0D, "ESC": 0x1B, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
    "LSHIFT": 0xA0, "LCTRL": 0xA2, "LALT": 0xA4,
}


class SendInputBackend:
    """Keyboard/mouse fallback. Analog inputs are thresholded to key presses."""

    name = "sendinput"
    analog = False

    def __init__(self, mapping: dict[str, str] | None = None, axis_repeat_hz: float = 20.0):
        # target → key name, e.g. {"pad.a": "SPACE"}
        self.mapping = mapping or {
            "pad.a": "SPACE",
            "pad.b": "CTRL",
            "pad.x": "E",
            "pad.y": "Q",
            "pad.lb": "1",
            "pad.rb": "2",
            "pad.start": "ESC",
        }
        # Analog → digital directions. These are *keys*, not pad targets, so they need
        # their own table: the old code added them to `wanted` and then filtered them
        # straight back out because they weren't in `self.mapping`, which meant analog
        # input never reached the keyboard at all.
        self.axis_keys = {
            "left_x+": "D", "left_x-": "A",
            "left_y+": "W", "left_y-": "S",
            "right_x+": "RIGHT", "right_x-": "LEFT",
            "right_y+": "UP", "right_y-": "DOWN",
            "lt": "X", "rt": "C",
        }
        self.analog_deadzone = 0.45
        self._held: set[str] = set()
        self._status = "SendInput ready (keyboard/mouse)"
        self._repeat = 1.0 / axis_repeat_hz
        self._next_axis = 0.0

    def open(self) -> bool:
        return True

    def _key(self, vk: int, up: bool) -> None:
        inp = _INPUT(type=INPUT_KEYBOARD)
        inp.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP if up else 0, time=0, dwExtraInfo=None)
        _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def _keycodes(self, pad: VirtualPad) -> set[int]:
        """Resolve a pad state to the set of virtual key codes that should be down."""
        codes: set[int] = set()
        for target in pad.buttons:
            name = self.mapping.get(target)
            if name and name.upper() in VK_CODES:
                codes.add(VK_CODES[name.upper()])

        dz = self.analog_deadzone
        for name, value in (
            ("left_x", pad.left_x), ("left_y", pad.left_y),
            ("right_x", pad.right_x), ("right_y", pad.right_y),
        ):
            if abs(value) > dz:
                key = self.axis_keys.get(f"{name}{'+' if value > 0 else '-'}")
                if key and key.upper() in VK_CODES:
                    codes.add(VK_CODES[key.upper()])

        for name, value in (("lt", pad.lt), ("rt", pad.rt)):
            if value > 0.5:
                key = self.axis_keys.get(name)
                if key and key.upper() in VK_CODES:
                    codes.add(VK_CODES[key.upper()])
        return codes

    def send(self, pad: VirtualPad) -> None:
        want = self._keycodes(pad)
        for vk in want - self._held:
            self._key(vk, False)
        for vk in self._held - want:
            self._key(vk, True)
        self._held = want

    def neutral(self) -> None:
        self.send(VirtualPad())

    def close(self) -> None:
        self.neutral()

    @property
    def status(self) -> str:
        return self._status


# --------------------------------------------------------------------- Null

class NullBackend:
    name = "null"
    analog = True

    def __init__(self) -> None:
        self.last = VirtualPad()
        self.history: list[VirtualPad] = []
        self._status = "null backend (nothing is sent)"

    def open(self) -> bool:
        return True

    def send(self, pad: VirtualPad) -> None:
        self.last = pad
        self.history.append(pad)
        del self.history[:-600]

    def neutral(self) -> None:
        self.last = VirtualPad()

    def close(self) -> None:
        pass

    @property
    def status(self) -> str:
        return self._status


# --------------------------------------------------------------------- factory

def create_backend(prefer: str = "vigem") -> InputBackend:
    order: list[type] = []
    if prefer == "sendinput":
        order = [SendInputBackend, NullBackend]
    elif prefer == "null":
        order = [NullBackend]
    else:
        order = [ViGEmBackend, SendInputBackend, NullBackend]

    for cls in order:
        b = cls()
        try:
            if b.open():
                return b
        except Exception:
            continue
    return NullBackend()


# --------------------------------------------------------------------- XInput readback

class XInputReader:
    """Reads what Windows thinks a pad looks like — the closed-loop Input Lab.

    This is what lets AIRCTRL *prove* it is driving the game rather than hoping.
    """

    def __init__(self, slot: int = 0):
        self.slot = slot
        self._dll = None
        try:
            self._dll = ctypes.WinDLL("xinput1_4.dll")
        except OSError:
            try:
                self._dll = ctypes.WinDLL("xinput1_3.dll")
            except OSError:
                self._dll = None
        self.available = self._dll is not None

    def read(self) -> dict[str, float] | None:
        if self._dll is None:
            return None
        state = (ctypes.c_ubyte * 16)()
        # XInputGetState(dwUserIndex, XINPUT_STATE*)
        rc = self._dll.XInputGetState(self.slot, ctypes.byref(state))
        if rc != 0:
            return None
        g = state
        lx = int.from_bytes(bytes(g[6:8]), "little", signed=True) / 32767.0
        ly = int.from_bytes(bytes(g[8:10]), "little", signed=True) / 32767.0
        rx = int.from_bytes(bytes(g[10:12]), "little", signed=True) / 32767.0
        ry = int.from_bytes(bytes(g[12:14]), "little", signed=True) / 32767.0
        lt = g[14] / 255.0
        rt = g[15] / 255.0
        return {
            "lx": lx, "ly": ly, "rx": rx, "ry": ry, "lt": lt, "rt": rt,
            "buttons": int.from_bytes(bytes(g[4:6]), "little"),
        }


def wait_for_pad(reader: XInputReader, timeout: float = 3.0) -> bool:
    """Block until Windows reports a connected pad (i.e. ViGEm finished enumerating)."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if reader.read() is not None:
            return True
        time.sleep(0.05)
    return False
