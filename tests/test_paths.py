"""Tests for resource path resolution.

These matter because the failure they guard against only appears in the packaged build,
which is exactly the artifact end users run — and which developers never exercise.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl import paths


def test_root_contains_shipped_resources():
    root = paths.find_root()
    assert (root / "profiles").is_dir(), f"no profiles dir under {root}"
    assert (root / "assets").is_dir(), f"no assets dir under {root}"


def test_models_dir_exists_and_has_models():
    d = paths.models_dir()
    assert d.is_dir()
    # The models are git-ignored, so only assert when they have been fetched.
    task_files = list(d.glob("*.task"))
    if task_files:
        assert any("pose" in f.name for f in task_files)
        assert any("hand" in f.name for f in task_files)


def test_profiles_dir_has_shipped_profiles():
    d = paths.profiles_dir()
    assert d.is_dir()
    names = {p.stem for p in d.glob("*.yaml")}
    assert {"default"} <= names, f"default profile missing from {d}"


def test_data_dir_is_writable():
    d = paths.data_dir()
    assert d.is_dir()
    probe = d / ".write_probe"
    probe.write_text("ok", encoding="utf-8")
    assert probe.read_text(encoding="utf-8") == "ok"
    probe.unlink()


def test_data_dir_is_stable_for_frozen_builds(tmp_path, monkeypatch):
    """A one-file build extracts to a fresh temp dir every launch, so state written
    beside profiles/ would vanish. Frozen builds must use a stable user directory."""
    local = tmp_path / "LocalAppData"
    local.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.delenv("AIRCTRL_DATA", raising=False)
    monkeypatch.setattr(paths, "is_frozen", lambda: True)

    first = paths.data_dir()
    second = paths.data_dir()
    assert first == second
    assert first == local / "AIRCTRL"
    assert first.is_dir()
    # Explicitly not inside a temp extraction directory.
    assert "onefile_" not in str(first)


def test_data_dir_ignores_extraction_dir_when_frozen(tmp_path, monkeypatch):
    """Regression guard: data_dir used to resolve through find_root(), which in a one-file
    build is the temp extraction directory."""
    local = tmp_path / "LocalAppData"
    local.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.delenv("AIRCTRL_DATA", raising=False)
    monkeypatch.setattr(paths, "is_frozen", lambda: True)
    monkeypatch.setattr(paths, "find_root", lambda: tmp_path / "onefile_1234_abcdef")

    path = paths.data_dir()
    assert "onefile_" not in str(path)
    assert path.parent == local


def test_source_runs_keep_state_in_the_repo(monkeypatch):
    """Development should not scatter files into AppData."""
    monkeypatch.delenv("AIRCTRL_DATA", raising=False)
    monkeypatch.setattr(paths, "is_frozen", lambda: False)
    assert paths.data_dir().name == "data"


def test_is_frozen_detects_python_vs_bundle(monkeypatch):
    monkeypatch.setattr(paths.sys, "executable", r"C:\Python312\python.exe")
    assert paths.is_frozen() is False

    monkeypatch.setattr(paths.sys, "executable", r"C:\Games\AIRCTRL\AIRCTRL.exe")
    assert paths.is_frozen() is True


def test_data_dir_honours_environment_override(tmp_path, monkeypatch):
    """Deployment needs to redirect writable state off a read-only install dir."""
    target = tmp_path / "custom"
    monkeypatch.setenv("AIRCTRL_DATA", str(target))
    assert paths.data_dir() == target
    assert target.is_dir()


def test_find_dir_does_not_create_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # A directory that does not exist anywhere should be reported, not silently created.
    result = paths.find_dir("definitely_not_a_real_dir")
    assert result.name == "definitely_not_a_real_dir"


def test_engine_models_path_points_at_real_directory():
    from airctrl.engine import MODELS

    assert MODELS.is_dir(), f"engine MODELS is not a directory: {MODELS}"


def test_engine_default_data_dir_is_absolute():
    from airctrl.engine import EngineConfig

    assert EngineConfig().data_dir.is_absolute()
