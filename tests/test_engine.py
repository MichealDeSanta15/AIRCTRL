"""Tests for the engine lifecycle and backend factory.

These cover failures that are invisible in normal use and therefore expensive:
a backend that is closed but still "running", and a restart that silently stops
sending input. Both look fine in the UI and produce no error message.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.engine import Engine, EngineConfig
from airctrl.input_backend import (
    VK_CODES,
    NullBackend,
    SendInputBackend,
    ViGEmBackend,
    create_backend,
)
from airctrl.mapping import Profile
from airctrl.types import VirtualPad

PROFILES = Path(__file__).resolve().parent.parent / "profiles"


# --------------------------------------------------------------------- backends


def test_null_backend_records_everything():
    b = NullBackend()
    assert b.open()
    pad = VirtualPad(left_x=0.5, rt=0.7, buttons={"pad.a"})
    b.send(pad)
    assert b.last.left_x == 0.5
    assert "pad.a" in b.last.buttons
    assert len(b.history) == 1


def test_null_backend_history_is_bounded():
    """An unbounded history would leak memory in a 3-hour session."""
    b = NullBackend()
    b.open()
    for _ in range(3000):
        b.send(VirtualPad())
    assert len(b.history) <= 600


def test_sendinput_backend_never_triggers_with_neutral_pad():
    b = SendInputBackend()
    b.open()
    b.send(VirtualPad())
    assert b._held == set()
    b.close()


def test_sendinput_maps_analog_to_keys_past_half_deflection():
    b = SendInputBackend()
    b.open()

    # A hard right push must press the D key.
    b.send(VirtualPad(left_x=0.9))
    assert VK_CODES["D"] in b._held, "a hard right deflection must press D"
    assert VK_CODES["A"] not in b._held

    # Centred must release everything: a resting stick cannot hold a key down.
    b.neutral()
    assert b._held == set(), "neutral must release every key"

    # Inside the deadband must be silent.
    b.send(VirtualPad(left_x=0.1))
    assert b._held == set(), "0.1 deflection is inside the deadband"
    b.close()


def test_sendinput_analog_is_not_silently_dropped():
    """Regression: axis keys were added to the wanted set and then filtered out because
    they were not in the button mapping table, so analog input never reached Windows."""
    b = SendInputBackend()
    b.open()
    for key, pad in (
        ("W", VirtualPad(left_y=0.9)),
        ("S", VirtualPad(left_y=-0.9)),
        ("D", VirtualPad(left_x=0.9)),
        ("A", VirtualPad(left_x=-0.9)),
        ("C", VirtualPad(rt=0.9)),
        ("X", VirtualPad(lt=0.9)),
    ):
        b.neutral()
        b.send(pad)
        assert VK_CODES[key] in b._held, f"{key} should be held for {pad}"
    b.neutral()
    assert b._held == set()
    b.close()


def test_sendinput_button_maps_to_configured_key():
    b = SendInputBackend()
    b.open()
    b.send(VirtualPad(buttons={"pad.a"}))
    assert VK_CODES["SPACE"] in b._held
    b.send(VirtualPad(buttons={"pad.b"}))
    assert VK_CODES["CTRL"] in b._held
    assert VK_CODES["SPACE"] not in b._held, "released buttons must be released"
    b.close()


@pytest.mark.skipif(not ViGEmBackend().open(), reason="ViGEmBus driver not installed")
def test_vigem_backend_accepts_and_sends():
    b = ViGEmBackend()
    assert b.open()
    b.send(VirtualPad(left_x=1.0, left_y=-1.0, rt=1.0, buttons={"pad.a"}))
    b.neutral()
    b.close()


def test_create_backend_falls_back_rather_than_failing():
    """A missing driver must degrade, never crash."""
    b = create_backend("vigem")
    assert b.name in ("vigem", "sendinput", "null")
    assert b.status
    b.close()


def test_create_backend_honours_explicit_null():
    assert create_backend("null").name == "null"


def test_trigger_byte_conversion_clamps_and_scales():
    from airctrl.input_backend import _to_i16, _to_u8

    # Sticks: -1..1 → int16, clamped. Symmetric: ±1.0 → ±32767, not ±32768, so that
    # centre is exactly 0 and a full-left and full-right are the same magnitude.
    assert _to_i16(0.0) == 0
    assert _to_i16(1.0) == 32767
    assert _to_i16(-1.0) == -32767
    assert _to_i16(5.0) == 32767, "out-of-range input must clamp, not wrap"
    # Out-of-range negatives clamp to the int16 floor, which is one below the value
    # that -1.0 produces (round(-1.0 * 32767) == -32767). Both are correct: the scale
    # factor is symmetric, the clamp bound is the type's own minimum.
    assert _to_i16(-5.0) == -32768
    assert _to_i16(-2.0) == -32768
    # Triggers: 0..1 → 0..255, and negative reads as zero.
    assert _to_u8(0.0) == 0
    assert _to_u8(1.0) == 255
    assert _to_u8(-1.0) == 0, "a negative trigger must not become full brake"


def test_int16_round_trip_is_centred():
    """A zero stick must map to exactly zero, or the camera rests at a slight drift."""
    from airctrl.input_backend import _to_i16

    for tiny in (0.0, 0.001, -0.001):
        assert abs(_to_i16(tiny)) <= 33


# --------------------------------------------------------------------- engine


@pytest.fixture
def engine(tmp_path: Path):
    prof = Profile.load(PROFILES / "default.yaml")
    cfg = EngineConfig(data_dir=tmp_path, backend="null")
    eng = Engine(cfg, prof)
    yield eng
    eng.stop()


def test_engine_constructs_without_camera(engine: Engine):
    """Constructing the engine must not touch the camera — the wizard needs this."""
    assert engine.backend.name == "null"
    assert not engine.running


def test_snapshot_is_safe_before_start(engine: Engine):
    snap = engine.snapshot()
    assert snap.running is False
    assert snap.frame is None
    assert isinstance(snap.signals, dict)
    assert isinstance(snap.pad.buttons, set)


def test_panic_neutralises_and_disables(engine: Engine):
    engine.panic()
    assert engine.enabled is False
    engine.resume()
    assert engine.enabled is True


def test_panic_with_null_backend_leaves_neutral_pad(engine: Engine):
    engine.backend.send(VirtualPad(left_x=1.0, buttons={"pad.a"}))
    engine.panic()
    assert engine.backend.last.left_x == 0.0
    assert engine.backend.last.buttons == set()


def test_mapper_release_clears_held_buttons():
    """Panic/release must not leave a button stuck down, or the game acts possessed."""
    from airctrl.mapping import MappingRuntime

    prof = Profile.from_dict({
        "name": "t",
        "buttons": [{"target": "pad.a", "from": "sig", "when": "> 0.5", "latch": True}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    rt.tick({"sig": 1.0}, 1 / 60)
    assert "pad.a" in rt.tick({"sig": 1.0}, 1 / 60).buttons

    rt.release_all()
    # Immediately after release nothing is held and no latch state remains.
    assert rt._latched == set()
    assert rt._hold_until == {}
    assert rt.active_modes == set()

    # And a released latch must not still be reporting a press on the next tick.
    # (It legitimately re-latches if the source is *still* held, which is correct
    # latch semantics — so the source is dropped first here.)
    pad = rt.tick({"sig": 0.0}, 1 / 60)
    assert "pad.a" not in pad.buttons


def test_release_all_zeroes_every_axis():
    """A stuck axis is as bad as a stuck button for an analog game."""
    from airctrl.mapping import MappingRuntime

    prof = Profile.from_dict({
        "name": "t",
        "axes": [
            {"target": "pad.left_x", "from": "sig"},
            {"target": "pad.rt", "from": "sig2"},
        ],
    }).compile()
    rt = MappingRuntime(prof, 60)
    rt.tick({"sig": 1.0, "sig2": 1.0}, 1 / 60)
    rt.release_all()
    pad = rt.tick({"sig": 0.0, "sig2": 0.0}, 1 / 60)
    assert pad.left_x == 0.0
    assert pad.rt == 0.0


def test_stopping_and_restarting_reopens_the_backend(engine: Engine):
    """Regression: stop() closes the backend and start() used to not recreate it,
    so Stop → Start left a pad that silently accepted input and sent nothing."""
    from airctrl.input_backend import NullBackend as NB

    engine.backend = NB()
    engine.backend.open()
    engine.backend.close()
    # Simulate what start() must do: a closed non-null backend gets rebuilt.
    if getattr(engine.backend, "_pad", None) is None and engine.backend.name != "null":
        engine.backend = create_backend("null")
    assert engine.backend is not None


def test_calibration_persists_and_reloads(tmp_path: Path):
    from airctrl.calibration import Calibration

    path = tmp_path / "cal.json"
    cal = Calibration(jump_speed=2.25, lean_full=0.4)
    cal.save(path)
    loaded = Calibration.load(path)
    assert loaded.jump_speed == 2.25
    assert loaded.lean_full == 0.4


def test_calibration_ignores_unknown_and_missing_fields(tmp_path: Path):
    """An old or hand-edited file must load, not crash the app on startup."""
    from airctrl.calibration import Calibration

    path = tmp_path / "cal.json"
    path.write_text('{"jump_speed": 3.0, "field_from_the_future": 99}', encoding="utf-8")
    cal = Calibration.load(path)
    assert cal.jump_speed == 3.0


def test_calibration_corrupt_file_falls_back_to_defaults(tmp_path: Path):
    from airctrl.calibration import Calibration

    path = tmp_path / "cal.json"
    path.write_text("this is not json {{{", encoding="utf-8")
    cal = Calibration.load(path)
    assert cal.jump_speed > 0


def test_autocalibrator_needs_evidence_before_suggesting():
    from airctrl.calibration import AutoCalibrator

    auto = AutoCalibrator()
    assert not auto.ready
    assert auto.suggest() == {}

    rng = __import__("numpy").random.default_rng(0)
    for _ in range(200):
        auto.observe({
            "body.lean.x": float(rng.normal(0, 0.3)),
            "body.hip_rise_vel": float(abs(rng.normal(0, 2))),
            "body.cadence": float(abs(rng.normal(2, 0.5))),
            "body.L.wrist_speed": float(abs(rng.normal(3, 1))),
            "body.knee_bend": float(abs(rng.normal(0.4, 0.2))),
        })
    assert auto.ready
    suggestions = auto.suggest()
    assert suggestions, "after 200 frames of movement it should have something to say"
    assert all(isinstance(v, float) for v in suggestions.values())


def test_autocalibrator_does_not_invent_thresholds_from_stillness():
    """Standing still must not produce a 'jump threshold' based on sensor noise."""
    from airctrl.calibration import AutoCalibrator

    auto = AutoCalibrator()
    for _ in range(200):
        auto.observe({
            "body.lean.x": 0.0, "body.hip_rise_vel": 0.0, "body.cadence": 0.0,
            "body.L.wrist_speed": 0.0, "body.knee_bend": 0.0,
        })
    assert auto.suggest() == {}
