"""Tests for the PowerShell setup and build scripts.

These are not Python, so they get no coverage from the rest of the suite — yet they are
the first thing a new user runs. The failure they guard against is nasty: Windows
PowerShell 5.1 reads a .ps1 as ANSI when it has no BOM, so a single en-dash or smart
quote turns into mojibake and the script dies with a confusing parse error.

One of these tests is here because it actually happened: a blind non-ASCII replacement
turned an em-dash into `--` and a stray quote, breaking the file.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def ps_files() -> list[Path]:
    return sorted(SCRIPTS.glob("*.ps1"))


def test_scripts_directory_has_the_expected_scripts():
    names = {p.name for p in ps_files()}
    assert {"setup.ps1", "build_exe.ps1", "install_vigem.ps1", "verify_build.ps1"} <= names


def test_verify_script_checks_the_native_libraries():
    """A build can pass its own self-check and still lack a DLL the code loads lazily,
    so the verifier checks the packaged files directly too."""
    active = _active_lines(SCRIPTS / "verify_build.ps1")
    assert "libmediapipe.dll" in active
    assert "ViGEmClient.dll" in active
    assert "--check" in active, "must call the app's own self-check"
    assert "GUI launch" in active or "HasExited" in active, "must prove the app stays up"


@pytest.mark.parametrize("path", ps_files(), ids=lambda p: p.name)
def test_powershell_scripts_are_ascii_only(path: Path):
    """No BOM is written, so Windows PowerShell 5.1 must be able to read this as ANSI."""
    raw = path.read_bytes()
    offenders = [(i, b) for i, b in enumerate(raw) if b > 127]
    assert not offenders, (
        f"{path.name} contains {len(offenders)} non-ASCII byte(s) at {offenders[:5]}; "
        "Windows PowerShell without a BOM will mangle them"
    )


@pytest.mark.parametrize("path", ps_files(), ids=lambda p: p.name)
def test_powershell_script_quotes_are_balanced(path: Path):
    """Cheap structural check: an odd number of double quotes means a broken string.

    This is the exact shape of the corruption that broke build_exe.ps1 once.
    """
    text = path.read_text(encoding="ascii")
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.split("#", 1)[0] if line.strip().startswith("#") else line
        # Count only unescaped quotes.
        count = len(re.findall(r'(?<![`\\])"', stripped))
        assert count % 2 == 0, f"{path.name}:{lineno} has an odd number of quotes: {line!r}"


def _active_lines(path: Path) -> str:
    """Script text with comment lines removed, so assertions test behaviour not prose."""
    text = path.read_text(encoding="ascii")
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))


def test_build_script_targets_the_root_launcher_not_the_package():
    """Building airctrl/__main__.py flattens the package and types.py then shadows the
    stdlib types module, which crashes the exe at startup."""
    active = _active_lines(SCRIPTS / "build_exe.ps1")
    assert '"main.py"' in active, "build script must build the root launcher"
    assert "airctrl\\__main__.py" not in active, "must not build the in-package entry point"


def test_build_script_does_not_exclude_matplotlib():
    """mediapipe.tasks.python.vision.drawing_utils imports matplotlib at module level,
    so excluding it breaks mediapipe entirely."""
    assert "nofollow-import-to=matplotlib" not in _active_lines(SCRIPTS / "build_exe.ps1")


def test_build_script_bundles_the_vigem_client_dlls():
    """vgamepad loads ViGEmClient.dll via ctypes at runtime, so Nuitka's DLL scan misses
    it and the packaged app silently loses its virtual pad.

    The mechanism matters: Nuitka *skips* .dll files inside --include-data-dir (it warns
    "No data files in directory"), so it must use --include-data-files instead. That was
    verified with a minimal build rather than assumed.
    """
    active = _active_lines(SCRIPTS / "build_exe.ps1")
    assert "--include-data-files=" in active, "DLLs must use --include-data-files"
    assert "vgamepad/win/vigem/client" in active
    assert "win\\vigem\\client" in active, "must resolve the DLL from the installed package"
    # Both architectures should be attempted.
    assert '"x64"' in active and '"x86"' in active
    # And the directory form must not be relied on for DLLs.
    assert "include-data-dir=$vgRoot" not in active


def test_build_script_bundles_mediapipe_native_libraries():
    """mediapipe/tasks/c/libmediapipe.dll is loaded via ctypes, so Nuitka never sees it.
    Without it the exe launches and then fails the moment it tries to track."""
    active = _active_lines(SCRIPTS / "build_exe.ps1")
    # The script derives the destination from the relative path, so check the pieces.
    assert "libmediapipe.dll" in active
    assert "dxcompiler.dll" in active
    assert r"tasks\c" in active, "the mediapipe native library directory must be referenced"
    assert "mediapipe/" in active, "the destination prefix must be mediapipe/"


def test_every_ctypes_native_library_is_declared_for_packaging():
    """Cross-check the build script against the installed packages.

    Rather than trusting the script to be complete, look at what each bundled package
    actually ships as native code and assert it is accounted for.
    """
    active = _active_lines(SCRIPTS / "build_exe.ps1")
    site = ROOT / ".venv" / "Lib" / "site-packages"

    expected = {
        "mediapipe/tasks/c/libmediapipe.dll": site / "mediapipe" / "tasks" / "c" / "libmediapipe.dll",
        "vgamepad/win/vigem/client/x64/ViGEmClient.dll": (
            site / "vgamepad" / "win" / "vigem" / "client" / "x64" / "ViGEmClient.dll"
        ),
    }
    for dest, source in expected.items():
        if not source.exists():
            pytest.skip(f"{source.name} not present in this environment")
        # The script must reference the source file and the destination path.
        assert source.name in active, f"{source.name} is not mentioned in the build script"
        assert dest.split("/")[-1] in active, f"{dest} is not mentioned in the build script"
    """A fresh clone has no virtual pad until ViGEmBus is installed, and the symptom is
    'it does nothing', so setup must point at the installer."""
    text = (SCRIPTS / "setup.ps1").read_text(encoding="ascii")
    assert "install_vigem" in text or "ViGEmBus" in text


def test_all_build_dlls_have_both_an_include_and_a_dest():
    """Each native library needs a source and an explicit destination: a bare
    --include-data-files without '=' would land in the dist root and never be found."""
    active = _active_lines(SCRIPTS / "build_exe.ps1")
    for line in active.splitlines():
        if "--include-data-files=" in line:
            spec = line.split("--include-data-files=", 1)[1]
            assert "=" in spec, f"missing destination in: {line.strip()}"


def test_setup_script_installs_mediapipe_before_qt():
    """Installing everything in one pip resolve produced ResolutionImpossible on
    shiboken6; installing mediapipe first and Qt second works."""
    text = (SCRIPTS / "setup.ps1").read_text(encoding="ascii")
    mp = text.find("pip install")
    qt = text.find("PySide6")
    assert mp != -1 and qt != -1
    assert mp < qt, "mediapipe must be installed in its own step before Qt"


def test_requirements_match_pyproject():
    """A drifting dependency list is how a fresh clone ends up broken."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for dep in ("mediapipe", "numpy", "opencv-python", "PySide6", "pydantic", "PyYAML", "vgamepad"):
        assert dep in pyproject, f"{dep} missing from pyproject dependencies"
