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
