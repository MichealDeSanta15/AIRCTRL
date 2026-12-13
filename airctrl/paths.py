"""Locate bundled resources whether running from source or from a frozen .exe.

Two layouts have to work:

* **source** — `profiles/` and `assets/` sit next to the `airctrl/` package
* **frozen** — Nuitka extracts into a temporary directory and puts the data dirs next
  to the executable, so `__file__` points somewhere completely different

Deriving paths from `__file__` alone works in development and silently breaks in the
one build users actually download, which is the worst possible failure mode. So the
search order is explicit: next to the executable first, then the source tree, then the
current working directory.
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path


def _candidates() -> list[Path]:
    out: list[Path] = []

    # 1. Next to the running executable (frozen builds, and manual installs).
    exe = getattr(sys, "executable", None)
    if exe:
        out.append(Path(exe).resolve().parent)

    # 2. The PyInstaller/Nuitka one-file extraction dir, if present.
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        out.append(Path(meipass))

    # 3. The source tree: <root>/airctrl/paths.py → <root>.
    out.append(Path(__file__).resolve().parent.parent)

    # 4. Where the user launched from.
    with contextlib.suppress(OSError):
        out.append(Path(os.getcwd()))

    return out


def find_root() -> Path:
    """Root directory containing `profiles/` and `assets/`."""
    candidates = _candidates()
    for base in candidates:
        if (base / "profiles").is_dir() or (base / "assets").is_dir():
            return base
    return candidates[-1]


def find_dir(name: str, create: bool = False) -> Path:
    """Locate one of the known resource directories."""
    for base in _candidates():
        candidate = base / name
        if candidate.is_dir():
            return candidate
    root = find_root() / name
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def models_dir() -> Path:
    return find_dir("assets") / "models"


def profiles_dir() -> Path:
    return find_dir("profiles")


def is_frozen() -> bool:
    """True when running from a compiled build rather than a Python interpreter.

    Detection is by executable name rather than by a flag because the flag differs
    between packagers, and getting this wrong silently sends user data somewhere
    temporary.
    """
    exe = getattr(sys, "executable", "") or ""
    return Path(exe).name.lower() not in ("python.exe", "pythonw.exe", "python3.exe", "")


def data_dir() -> Path:
    """Writable user state: calibration, recorded gestures, logs.

    Must be stable across launches. This is subtle in a one-file build: Nuitka extracts
    the bundle to a fresh temp directory every run, so anything written next to
    `profiles/` would vanish between sessions — the user would re-calibrate forever and
    never know why. Frozen builds therefore use %LOCALAPPDATA%, and source runs keep
    their state inside the repo so development is predictable.
    """
    override = os.environ.get("AIRCTRL_DATA")
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path

    if is_frozen():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(base) / "AIRCTRL"
        path.mkdir(parents=True, exist_ok=True)
        return path

    path = find_root() / "data"
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        fallback = Path.home() / ".airctrl"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
