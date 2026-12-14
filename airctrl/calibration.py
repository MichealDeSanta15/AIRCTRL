"""Calibration: learn the player, not the other way round.

Stored as a small JSON blob per user/camera. Everything has a sane default so the
app works on first launch, and every field is *evidence-based*: the auto-calibrator
watches you play and proposes a value with a confidence, instead of you guessing a
number on a slider.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Calibration:
    # Geometry
    standing_hip_rise: float = 0.0  # hip height baseline (normalised units)
    shoulder_width: float = 0.35  # metres, measured

    # Motion bands
    jump_speed: float = 1.6  # body.hip_rise_vel at which a jump is certain
    crouch_depth: float = 0.55  # body.knee_bend at which a crouch is certain
    lean_full: float = 0.55  # |body.lean.x| giving full stick deflection
    walk_hz: float = 1.30
    sprint_hz: float = 3.10
    punch_speed: float = 3.0  # m/s wrist speed considered a full punch
    punch_reach: float = 0.75  # arm extension at full punch

    # Hands
    pinch_closed: float = 0.75  # hand.*.pinch at full pinch
    trigger_close: float = 0.45  # thumb travel, normalised
    wheel_span: float = 0.30  # metres between hands on the imaginary wheel

    # Meta
    updated: float = field(default_factory=time.time)
    samples: int = 0
    version: int = 1

    # Response shaping. These exist because profile deadzones are educated guesses: how
    # far someone must lean before an axis moves, and how much smoothing feels right,
    # depends on the person and the camera. Two global knobs cover almost all of that
    # tuning without hand-editing YAML.
    sensitivity: float = 1.0  # multiplies stick deflection. >1 = moves sooner
    smoothing: float = 1.0  # multiplies every response_ms. >1 = steadier, slower

    # ------------------------------------------------------------------ io

    @classmethod
    def load(cls, path: Path) -> Calibration:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**known)
        except (OSError, ValueError):
            return cls()

    def save(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.updated = time.time()
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def merged(self, **overrides: float) -> Calibration:
        return Calibration(**{**asdict(self), **overrides})


class AutoCalibrator:
    """Passive observer. Proposes thresholds the user actually produces.

    Runs on every frame, keeps running percentiles, and only emits suggestions once
    it has enough evidence. Nothing is applied automatically unless the caller wants
    `apply=True` — silent self-modifying behaviour is a support nightmare.
    """

    def __init__(self, window: int = 900):
        self.window = window
        self._lean: list[float] = []
        self._jump: list[float] = []
        self._cadence: list[float] = []
        self._punch: list[float] = []
        self._knee: list[float] = []
        self.samples = 0

    @staticmethod
    def _pct(vals: list[float], p: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        i = min(len(s) - 1, max(0, round(p * (len(s) - 1))))
        return s[i]

    def observe(self, feats: dict[str, float]) -> None:
        self.samples += 1
        if len(self._lean) >= self.window:
            self._lean.pop(0)
            self._jump.pop(0)
            self._cadence.pop(0)
            self._punch.pop(0)
            self._knee.pop(0)
        self._lean.append(abs(feats.get("body.lean.x", 0.0)))
        self._jump.append(feats.get("body.hip_rise_vel", 0.0))
        self._cadence.append(feats.get("body.cadence", 0.0))
        self._punch.append(
            max(feats.get("body.L.wrist_speed", 0.0), feats.get("body.R.wrist_speed", 0.0))
        )
        self._knee.append(feats.get("body.knee_bend", 0.0))

    @property
    def ready(self) -> bool:
        return self.samples >= 120

    def suggest(self) -> dict[str, float]:
        if not self.ready:
            return {}
        out: dict[str, float] = {}
        # The 90th percentile of "how far you actually lean" is a fair full-deflection point.
        lean90 = self._pct(self._lean, 0.90)
        if lean90 > 0.12:
            out["lean_full"] = round(min(1.2, lean90 * 1.05), 3)
        # Jump: your real jump peaks should be clearly above the p99 of standing noise.
        jump99 = self._pct(self._jump, 0.99)
        if jump99 > 0.6:
            out["jump_speed"] = round(min(12.0, max(1.0, jump99 * 0.62)), 3)
        # Cadence band from observed walking (p60) and running (p95).
        walk = self._pct(self._cadence, 0.60)
        run = self._pct(self._cadence, 0.95)
        if 0.4 < walk < 2.2:
            out["walk_hz"] = round(walk, 3)
        if run > walk * 1.25:
            out["sprint_hz"] = round(run, 3)
        # Punching: your fast movers, not your arm-tracking noise.
        punch98 = self._pct(self._punch, 0.98)
        if punch98 > 0.8:
            out["punch_speed"] = round(min(9.0, punch98 * 0.72), 3)
        knee98 = self._pct(self._knee, 0.98)
        if knee98 > 0.2:
            out["crouch_depth"] = round(min(1.0, knee98), 3)
        return out
