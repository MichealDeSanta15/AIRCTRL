"""Tests for profile serialisation, validation and the editor's data safety.

The editor is dangerous in a specific way: it rebuilds a profile from form widgets and
writes it back to disk. If it drops fields it does not know about — most importantly
`modes`, which have no table UI — then opening a profile in the GUI and pressing Save
silently destroys hand-written work. These tests exist to make that impossible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from airctrl.mapping import AxisMap, ButtonMap, MappingRuntime, Profile, ProfileError

PROFILES = Path(__file__).resolve().parent.parent / "profiles"


def test_round_trip_preserves_everything():
    """dump → load must be lossless for a profile that uses every feature."""
    original = Profile.from_dict({
        "name": "round trip",
        "description": "hello",
        "backend": "sendinput",
        "axes": [
            {"target": "pad.left_x", "from": "body.lean.x", "deadzone": 0.11, "curve": 1.4,
             "response_ms": 40, "invert": True},
            {"target": "pad.rt", "from": "body.speed", "clamp": [0.0, 0.8]},
            {"target": "pad.left_y", "from": "body.lean.z", "invert_source": True},
        ],
        "buttons": [
            {"target": "pad.a", "from": "body.jump", "when": "> 0.6", "hold_ms": 80,
             "cooldown_ms": 400, "latch": True},
        ],
        "modes": [
            {"name": "aim", "enter": "hand.R.is_gun > 0.5", "exit": "hand.R.is_gun < 0.5",
             "priority": 50, "axes": [{"target": "pad.right_x", "from": "hand.R.aim.yaw"}],
             "buttons": [{"target": "pad.rt", "from": "hand.R.trigger", "when": "> 0.5"}]},
        ],
    })
    dumped = original.to_dict()
    restored = Profile.from_dict(dumped)

    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.backend == original.backend

    assert len(restored.axes) == len(original.axes)
    for a, b in zip(original.axes, restored.axes, strict=True):
        assert a.target == b.target
        assert a.source == b.source
        assert a.deadzone == b.deadzone
        assert a.curve == b.curve
        assert a.response_ms == b.response_ms
        assert a.invert == b.invert
        assert a.lo == b.lo and a.hi == b.hi

    assert restored.axes[0].invert is True
    # invert_source must survive a round trip. Losing it silently flips an axis, and the
    # shipped desk profile depends on it for forward/back and camera pitch.
    assert restored.axes[2].invert_source is True
    assert restored.buttons[0].latch is True
    assert restored.buttons[0].hold_ms == 80
    assert restored.buttons[0].cooldown_ms == 400

    assert len(restored.modes) == 1
    assert restored.modes[0].name == "aim"
    assert restored.modes[0].priority == 50
    assert len(restored.modes[0].axes) == 1
    assert len(restored.modes[0].buttons) == 1


def test_round_trip_through_yaml_text(tmp_path: Path):
    for path in PROFILES.glob("*.yaml"):
        prof = Profile.load(path)
        out = tmp_path / path.name
        prof.save(out)

        reloaded = Profile.load(out)
        before, after = prof.to_dict(), reloaded.to_dict()
        assert before["axes"] == after["axes"], f"{path.name}: axes changed on round trip"
        assert before["buttons"] == after["buttons"], f"{path.name}: buttons changed"
        assert before["modes"] == after["modes"], f"{path.name}: modes changed"
        assert before["name"] == after["name"]


def test_missing_file_raises_clearly():
    import pytest

    with pytest.raises(FileNotFoundError):
        Profile.load(PROFILES / "does_not_exist.yaml")


def test_shorthand_when_is_expanded_to_full_expression():
    """`when: "> 0.6"` is user-friendly shorthand, not a real expression."""
    b = Profile.from_dict({
        "name": "t",
        "buttons": [{"target": "pad.a", "from": "body.jump", "when": "> 0.6"}],
    }).buttons[0]
    assert b.threshold == 0.6
    assert b.when == "body.jump > 0.6"


def test_validation_catches_unknown_signal():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.left_x", "from": "not.a.real.signal"}],
    })
    problems = prof.validate({"body.lean.x"})
    assert any("not.a.real.signal" in p for p in problems)


def test_validation_catches_duplicate_axis():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [
            {"target": "pad.left_x", "from": "body.lean.x"},
            {"target": "pad.left_x", "from": "body.lean.z"},
        ],
    })
    assert any("twice" in p for p in prof.validate())


def test_validation_catches_cooldown_shorter_than_hold():
    prof = Profile.from_dict({
        "name": "t",
        "buttons": [{"target": "pad.a", "from": "body.jump", "hold_ms": 500, "cooldown_ms": 100}],
    })
    assert any("cooldown" in p for p in prof.validate())


def test_unknown_target_is_rejected_at_parse_time():
    import pytest

    with pytest.raises(ProfileError):
        Profile.from_dict({"name": "t", "axes": [{"target": "pad.nonsense", "from": "body.jump"}]})
    with pytest.raises(ProfileError):
        Profile.from_dict({"name": "t", "buttons": [{"target": "pad.nope", "from": "body.jump"}]})


def test_editor_preserves_modes_not_represented_in_tables(tmp_path: Path):
    """The specific data-loss case: modes have no table UI.

    Simulated here without Qt by mimicking exactly what the editor does: build a profile
    from the editable fields, then re-attach modes from the file on disk before saving.
    """
    src = PROFILES / "default.yaml"
    working = tmp_path / "working.yaml"
    working.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    loaded = Profile.load(working)
    assert loaded.modes, "fixture assumption: default profile has modes"

    # What the editor's build_profile() does:
    edited = Profile(name="Edited", backend=loaded.backend)
    edited.axes = list(loaded.axes)
    edited.buttons = list(loaded.buttons)
    edited.modes = list(Profile.load(working).modes)  # re-attached from disk
    edited.compile()
    edited.save(working)

    saved = yaml.safe_load(working.read_text(encoding="utf-8"))
    assert saved["name"] == "Edited"
    assert [m["name"] for m in saved["modes"]] == [m.name for m in loaded.modes], (
        "saving through the editor dropped modes that have no GUI representation"
    )
    assert len(saved["axes"]) == len(loaded.axes)
    assert len(saved["buttons"]) == len(loaded.buttons)


def test_axis_defaults_depend_on_target_kind():
    """Sticks default to -1..1, triggers to 0..1. Mixing them up makes a trigger
    read full deflection at rest."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [
            {"target": "pad.left_x", "from": "body.lean.x"},
            {"target": "pad.rt", "from": "body.speed"},
        ],
    })
    stick, trigger = prof.axes
    assert (stick.lo, stick.hi) == (-1.0, 1.0)
    assert (trigger.lo, trigger.hi) == (0.0, 1.0)


def test_trigger_source_negative_reads_zero_not_full():
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.lt", "from": "body.lean.x"}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    # A leftward lean must not slam the brake on.
    assert rt.tick({"body.lean.x": -1.0}, 1 / 60).lt == 0.0
    assert rt.tick({"body.lean.x": 1.0}, 1 / 60).lt == 1.0


def test_deadzone_rescales_to_full_range():
    """After the deadzone, a small movement past it must still reach near-full output,
    otherwise every profile feels sluggish at the edges."""
    prof = Profile.from_dict({
        "name": "t",
        "axes": [{"target": "pad.left_x", "from": "sig", "deadzone": 0.5}],
    }).compile()
    rt = MappingRuntime(prof, 60)
    assert rt.tick({"sig": 0.5}, 1 / 60).left_x == 0.0
    assert rt.tick({"sig": 1.0}, 1 / 60).left_x > 0.95


def test_all_shipped_profiles_are_valid_and_usable():
    for path in sorted(PROFILES.glob("*.yaml")):
        prof = Profile.load(path)
        problems = prof.validate()
        assert not problems, f"{path.name}: {problems}"
        assert prof.axes, f"{path.name} maps no axes"
        assert prof.buttons or prof.modes, f"{path.name} maps no buttons"


def test_every_axis_needs_a_source_and_every_button_a_target():
    import pytest

    for bad in (
        {"name": "t", "axes": [{"target": "pad.left_x"}]},
        {"name": "t", "axes": [{"from": "body.lean.x"}]},
        {"name": "t", "buttons": [{"target": "pad.a"}]},
        {"name": "t", "buttons": [{"from": "body.jump"}]},
    ):
        with pytest.raises(ProfileError):
            Profile.from_dict(bad)


def test_build_from_scratch_has_sane_defaults():
    a = AxisMap(target="pad.left_x", source="body.lean.x")
    b = ButtonMap(target="pad.a", source="body.jump")
    prof = Profile(name="scratch", axes=[a], buttons=[b])
    prof.compile()
    assert not prof.validate()
    assert a.curve == 1.0
    assert b.hold_ms == 60
