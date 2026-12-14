"""Mapping DSL: declarative profile → pad state.

A profile is pure data: *which signal drives which axis*, with deadzone, response
curve and smoothing. No code generation, no `eval` of arbitrary Python — expressions
are parsed with `ast` against a strict whitelist, so profiles are safe to share.

Axis convention
---------------
* stick targets (``pad.left_x`` …) accept signed input and output -1 … +1
* trigger targets (``pad.lt``, ``pad.rt``) take the magnitude and output 0 … 1

So the same signal (e.g. ``body.lean.x`` in -1…1) can drive a stick as-is, or a
trigger by magnitude.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .centering import CenteringBank
from .types import VirtualPad

STICK_TARGETS = {"pad.left_x", "pad.left_y", "pad.right_x", "pad.right_y"}
TRIGGER_TARGETS = {"pad.lt", "pad.rt"}
AXES = STICK_TARGETS | TRIGGER_TARGETS

# Signals that describe a *deviation from a neutral pose* rather than a magnitude.
# Only these can meaningfully be auto-centred: centring a trigger or a speed would
# subtract the very thing you are trying to express.
CENTRED_SOURCES = {
    "body.lean.x", "body.lean.z", "body.lean.y",
    "body.stance",
    "hand.L.pos.x", "hand.L.pos.y", "hand.R.pos.x", "hand.R.pos.y",
    "hand.L.aim.yaw", "hand.L.aim.pitch", "hand.R.aim.yaw", "hand.R.aim.pitch",
    "hand.L.roll", "hand.R.roll",
    "prop.wheel.angle",
    "prop.sword.L.angle", "prop.sword.R.angle",
    "prop.gun.L.yaw", "prop.gun.R.yaw", "prop.gun.L.pitch", "prop.gun.R.pitch",
}
BUTTONS = {
    "pad.a", "pad.b", "pad.x", "pad.y",
    "pad.lb", "pad.rb", "pad.ls", "pad.rs",
    "pad.back", "pad.start",
    "pad.dpad_up", "pad.dpad_down", "pad.dpad_left", "pad.dpad_right",
}
SIGNAL_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
SHORTHAND_RE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")


class ProfileError(ValueError):
    pass


# --------------------------------------------------------------------- expressions

_ALLOWED = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.Constant, ast.Name, ast.Load, ast.Call,
    # signals["x"] — inserted by compile_expr for dotted signal names
    ast.Subscript,
)
_ALLOWED_FUNCS = {"abs": abs, "min": min, "max": max, "round": round, "active": None}
_SIGNAL_TOKEN = re.compile(r"(?<!['\"])\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b")


def _validate(tree: ast.AST) -> None:
    for n in ast.walk(tree):
        if not isinstance(n, _ALLOWED):
            raise ProfileError(f"disallowed syntax: {type(n).__name__}")
        if isinstance(n, ast.Name):
            if n.id.startswith("__"):
                raise ProfileError("disallowed name")
            if n.id not in _ALLOWED_FUNCS and n.id != "signals":
                raise ProfileError(f"unknown name {n.id!r}")
        if isinstance(n, ast.Call) and (
            not isinstance(n.func, ast.Name) or n.func.id not in _ALLOWED_FUNCS
        ):
            raise ProfileError("only abs/min/max/round/active may be called")


class _SignalsProxy(dict):
    def __missing__(self, key: str) -> float:
        return 0.0


def compile_expr(expr: str, valid_signals: set[str] | None = None) -> ast.Expression:
    """Compile a profile expression, validating it once at profile-load time."""
    text = expr.strip()
    if not text:
        return ast.parse("True", mode="eval")

    # `body.lean.x > 0.5` → `signals['body.lean.x'] > 0.5`
    def repl(m: re.Match) -> str:
        key = m.group(1)
        if valid_signals is not None and key not in valid_signals and not key.startswith("state."):
            raise ProfileError(f"unknown signal {key!r}")
        return f"signals[{key!r}]"

    py = _SIGNAL_TOKEN.sub(repl, text)
    try:
        tree = ast.parse(py, mode="eval")
    except SyntaxError as exc:
        raise ProfileError(f"cannot parse {expr!r}: {exc.msg}") from exc
    _validate(tree)
    return tree


class CompiledExpr:
    __slots__ = ("code", "src", "tree")

    def __init__(self, expr: str, valid_signals: set[str] | None = None):
        self.tree = compile_expr(expr, valid_signals)
        self.code = compile(self.tree, "<profile>", "eval")
        self.src = expr

    def __call__(self, signals: dict[str, float], modes: set[str]) -> bool:
        ns = {
            "signals": _SignalsProxy(signals),
            "active": lambda name: name in modes,
            **{k: v for k, v in _ALLOWED_FUNCS.items() if v is not None},
        }
        try:
            return bool(eval(self.code, {"__builtins__": {}}, ns))
        except Exception:
            # A broken expression must never kill input: fall through to "did not fire"
            # rather than letting the mapper thread die mid-game.
            return False


# --------------------------------------------------------------------- schema


@dataclass
class AxisMap:
    target: str
    source: str
    deadzone: float = 0.0
    curve: float = 1.0
    invert: bool = False
    invert_source: bool = False
    scale: float = 1.0
    offset: float = 0.0
    lo: float = -1.0
    hi: float = 1.0
    response_ms: float = 0.0
    gate: str = ""  # optional: axis only updates while true, else returns to 0
    center: bool | None = None  # None = decide from target+source

    def centered(self) -> bool:
        """Should this axis be measured relative to the player's neutral pose?

        Sticks fed by a pose signal: yes, always. Triggers and magnitudes: never.
        An explicit `center: true|false` in the profile overrides the guess.
        """
        if self.center is not None:
            return self.center
        return self.target in STICK_TARGETS and self.source in CENTRED_SOURCES

    @property
    def is_trigger(self) -> bool:
        return self.target in TRIGGER_TARGETS


@dataclass
class ButtonMap:
    target: str
    source: str
    when: str = ""
    threshold: float | None = None
    hold_ms: int = 60
    cooldown_ms: int = 150
    latch: bool = False


@dataclass
class Mode:
    name: str
    enter: str
    exit: str = ""
    axes: list[AxisMap] = field(default_factory=list)
    buttons: list[ButtonMap] = field(default_factory=list)
    priority: int = 10
    _enter: CompiledExpr | None = None
    _exit: CompiledExpr | None = None


@dataclass
class Profile:
    name: str = "untitled"
    description: str = ""
    backend: str = "vigem"
    axes: list[AxisMap] = field(default_factory=list)
    buttons: list[ButtonMap] = field(default_factory=list)
    modes: list[Mode] = field(default_factory=list)
    hotkey_panic: str = "f10"

    # ---------------------------------------------------------------- parsing

    @classmethod
    def from_dict(cls, raw: dict) -> Profile:
        if not isinstance(raw, dict):
            raise ProfileError("profile root must be a mapping")

        def parse_axis(d: dict) -> AxisMap:
            target = str(d.get("target", ""))
            if target not in AXES:
                raise ProfileError(f"unknown axis {target!r} (known: {sorted(AXES)})")
            src = str(d.get("from", d.get("source", "")))
            if not SIGNAL_RE.match(src):
                raise ProfileError(f"bad axis source {src!r}")
            default_lo, default_hi = ((0.0, 1.0) if target in TRIGGER_TARGETS else (-1.0, 1.0))
            clamp = d.get("clamp")
            lo, hi = (float(clamp[0]), float(clamp[1])) if clamp else (default_lo, default_hi)
            return AxisMap(
                target=target,
                source=src,
                deadzone=float(d.get("deadzone", d.get("dz", 0.0))),
                curve=float(d.get("curve", 1.0)),
                invert=bool(d.get("invert", False)),
                invert_source=bool(d.get("invert_source", False)),
                scale=float(d.get("scale", 1.0)),
                offset=float(d.get("offset", 0.0)),
                lo=lo,
                hi=hi,
                response_ms=float(d.get("response_ms", 0.0)),
                gate=str(d.get("gate", "")),
                center=(None if d.get("center") is None else bool(d["center"])),
            )

        def parse_button(d: dict) -> ButtonMap:
            target = str(d.get("target", ""))
            # Triggers may also be driven as buttons: some games only read the digital
            # edge, and a 40 ms pulse is cheaper than an analog ramp.
            if target not in BUTTONS and target not in TRIGGER_TARGETS:
                raise ProfileError(f"unknown button {target!r}")
            src = str(d.get("from", d.get("source", "")))
            if not SIGNAL_RE.match(src):
                raise ProfileError(f"bad button source {src!r}")
            when = str(d.get("when", "")).strip()
            threshold: float | None = None
            if when:
                m = SHORTHAND_RE.match(when)
                if m:  # `when: "> 0.55"` compares the source itself
                    op, num = m.group(1), float(m.group(2))
                    threshold = num
                    when = f"{src} {op} {num}"
            return ButtonMap(
                target=target,
                source=src,
                when=when,
                threshold=threshold,
                hold_ms=int(d.get("hold_ms", d.get("hold", 60))),
                cooldown_ms=int(d.get("cooldown_ms", d.get("cool", 150))),
                latch=bool(d.get("latch", False)),
            )

        def parse_mode(d: dict) -> Mode:
            name = str(d.get("name", "")).strip()
            if not name:
                raise ProfileError("modes need a name")
            return Mode(
                name=name,
                enter=str(d.get("enter", "")),
                exit=str(d.get("exit", "")),
                axes=[parse_axis(a) for a in d.get("axes", [])],
                buttons=[parse_button(b) for b in d.get("buttons", [])],
                priority=int(d.get("priority", 10)),
            )

        return cls(
            name=str(raw.get("name", "untitled")),
            description=str(raw.get("description", "")),
            backend=str(raw.get("backend", "vigem")),
            axes=[parse_axis(a) for a in raw.get("axes", [])],
            buttons=[parse_button(b) for b in raw.get("buttons", [])],
            modes=[parse_mode(m) for m in raw.get("modes", [])],
            hotkey_panic=str(raw.get("hotkey_panic", "f10")),
        )

    @classmethod
    def load(cls, path: Path | str) -> Profile:
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        prof = cls.from_dict(raw)
        prof.compile()
        return prof

    # ---------------------------------------------------------------- compile

    def compile(self, valid_signals: set[str] | None = None) -> Profile:
        """Resolve every expression once. Call after loading and after any edit."""
        for b in self.buttons:
            b.when = b.when  # normalised in from_dict
        for m in self.modes:
            m._enter = CompiledExpr(m.enter or "False", valid_signals)
            m._exit = CompiledExpr(m.exit or "False", valid_signals)
        return self

    # ---------------------------------------------------------------- output

    def to_dict(self) -> dict:
        def axis_dict(a: AxisMap) -> dict:
            d: dict = {"target": a.target, "from": a.source}
            if a.deadzone:
                d["deadzone"] = round(a.deadzone, 3)
            if a.curve != 1.0:
                d["curve"] = a.curve
            if a.invert:
                d["invert"] = True
            if a.invert_source:
                # Easy to forget, and losing it silently flips an axis: the desk profile
                # relies on this for forward/back and camera pitch.
                d["invert_source"] = True
            if a.scale != 1.0:
                d["scale"] = a.scale
            if a.offset:
                d["offset"] = a.offset
            default = (0.0, 1.0) if a.is_trigger else (-1.0, 1.0)
            if (a.lo, a.hi) != default:
                d["clamp"] = [a.lo, a.hi]
            if a.response_ms:
                d["response_ms"] = a.response_ms
            if a.gate:
                d["gate"] = a.gate
            if a.center is not None:
                d["center"] = a.center
            return d

        def button_dict(b: ButtonMap) -> dict:
            d: dict = {"target": b.target, "from": b.source}
            if b.when:
                d["when"] = b.when
            if b.hold_ms != 60:
                d["hold_ms"] = b.hold_ms
            if b.cooldown_ms != 150:
                d["cooldown_ms"] = b.cooldown_ms
            if b.latch:
                d["latch"] = True
            return d

        return {
            "name": self.name,
            **({"description": self.description} if self.description else {}),
            "backend": self.backend,
            "hotkey_panic": self.hotkey_panic,
            "axes": [axis_dict(a) for a in self.axes],
            "buttons": [button_dict(b) for b in self.buttons],
            "modes": [
                {
                    "name": m.name,
                    **({"enter": m.enter} if m.enter else {}),
                    **({"exit": m.exit} if m.exit else {}),
                    **({"priority": m.priority} if m.priority != 10 else {}),
                    "axes": [axis_dict(a) for a in m.axes],
                    "buttons": [button_dict(b) for b in m.buttons],
                }
                for m in self.modes
            ],
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")

    def validate(self, valid_signals: set[str] | None = None) -> list[str]:
        problems: list[str] = []

        def check_source(source: str, where: str) -> None:
            """A source that is not a real signal is the most common profile bug.

            It fails silently at runtime (the proxy returns 0.0), so the mapping looks
            configured but never fires. Catching it at validate time is the whole point.
            """
            if valid_signals is None:
                return
            if source in valid_signals:
                return
            if source.startswith("gesture.") or source.startswith("state."):
                return  # dynamic namespaces, resolved at runtime
            problems.append(f"{where}: unknown signal {source!r}")

        seen: set[str] = set()
        for a in self.axes:
            if a.target in seen:
                problems.append(f"{a.target} mapped twice in base axes")
            seen.add(a.target)
            check_source(a.source, a.target)
            if not 0 <= a.deadzone < 0.95:
                problems.append(f"{a.target}: deadzone must be 0..0.94")
            if a.curve <= 0:
                problems.append(f"{a.target}: curve must be > 0")
            if a.lo >= a.hi:
                problems.append(f"{a.target}: clamp lo must be < hi")
        for b in self.buttons:
            check_source(b.source, b.target)
            if b.when:
                try:
                    CompiledExpr(b.when, valid_signals)
                except ProfileError as exc:
                    problems.append(f"{b.target}: {exc}")
            if b.cooldown_ms < b.hold_ms:
                problems.append(f"{b.target}: cooldown shorter than hold")
        for m in self.modes:
            if not m.enter:
                problems.append(f"mode {m.name}: missing enter condition")
            for a in m.axes:
                check_source(a.source, f"mode {m.name}/{a.target}")
            for b in m.buttons:
                check_source(b.source, f"mode {m.name}/{b.target}")
            for expr, label in ((m.enter, "enter"), (m.exit, "exit")):
                if expr:
                    try:
                        CompiledExpr(expr, valid_signals)
                    except ProfileError as exc:
                        problems.append(f"mode {m.name} {label}: {exc}")
        return problems


# --------------------------------------------------------------------- runtime


def _shape(x: float, deadzone: float, curve: float) -> float:
    """Deadzone (rescaled) then signed power curve."""
    dz = max(0.0, min(deadzone, 0.94))
    if abs(x) <= dz:
        return 0.0
    if dz > 0:
        x = (abs(x) - dz) / (1.0 - dz) * (1.0 if x > 0 else -1.0)
    x = max(-1.0, min(1.0, x))
    if curve != 1.0:
        s = -1.0 if x < 0 else 1.0
        x = s * (abs(x) ** curve)
    return x


class MappingRuntime:
    """Turns signals into a VirtualPad at a fixed tick rate."""

    def __init__(self, profile: Profile, tick_hz: float = 60.0):
        self.profile = profile
        self.dt = 1.0 / tick_hz
        self._t = 0.0
        self.active_modes: set[str] = set()
        self._axis_state: dict[str, float] = {}
        self._hold_until: dict[str, float] = {}
        self._next_ok: dict[str, float] = {}
        # Buttons start armed: "nothing has fired yet" is the armed state.
        self._armed: set[str] = {b.target for b in profile.buttons}
        for m in profile.modes:
            self._armed.update(b.target for b in m.buttons)
        self._latched: set[str] = set()
        self._signals: dict[str, float] = {}
        self._gate_cache: dict[str, CompiledExpr] = {}
        # Auto-centering: the fix for "the camera rotates on its own". See centering.py.
        self.centering = CenteringBank(capture_seconds=1.5, hz=tick_hz)
        # Response shaping, adjustable live from the dashboard. Profile deadzones are
        # guesses; these let the player correct them without editing YAML.
        self.sensitivity = 1.0
        self.smoothing = 1.0
        # Last centred input and output per axis, for the tuning UI. Without this the
        # user can only see the end result, not which stage is misbehaving.
        self.last_input: dict[str, float] = {}
        self.last_output: dict[str, float] = {}

    @property
    def centering_active(self) -> bool:
        return self.centering.capturing(self._t)

    def recenter(self) -> None:
        """Start a fresh neutral capture (startup, profile change, or the UI button)."""
        self.centering.reset_all()
        self.centering.begin_capture(self._t)
        self._axis_state.clear()

    # ---------------------------------------------------------------- internals

    def _gate_ok(self, gate: str) -> bool:
        if not gate:
            return True
        expr = self._gate_cache.get(gate)
        if expr is None:
            try:
                expr = CompiledExpr(gate)
            except ProfileError:
                return True
            self._gate_cache[gate] = expr
        return expr(self._signals, self.active_modes)

    def _target_for(self, amap: AxisMap, value: float) -> float:
        if amap.invert_source:
            value = -value
        if amap.is_trigger:
            # Triggers are unipolar: negative input is *zero*, not full deflection.
            # (Using abs() here was the classic bug — braking while steering left.)
            value = max(0.0, value)
        v = value * amap.scale + amap.offset
        v = _shape(v, amap.deadzone, amap.curve)

        # Global sensitivity, applied after the deadzone so the deadzone keeps its
        # authored meaning. Clamped, because overshooting past full deflection is not
        # "more sensitive", it is just a stick pinned at the edge.
        if self.sensitivity != 1.0:
            v = max(-1.0, min(1.0, v * self.sensitivity))
        if amap.invert:
            v = -v
        # Map shaped -1..1 (or 0..1 for triggers) into the target's range.
        if amap.is_trigger:
            out = amap.lo + max(0.0, v) * (amap.hi - amap.lo)
        else:
            out = amap.lo + (v + 1.0) * 0.5 * (amap.hi - amap.lo)
        return max(min(amap.lo, amap.hi), min(max(amap.lo, amap.hi), out))

    def _apply_axis(self, amap: AxisMap, out: dict[str, float]) -> None:
        if not self._gate_ok(amap.gate):
            out[amap.target] = 0.0
            self._axis_state[amap.target] = 0.0
            return
        raw = self._signals.get(amap.source, 0.0)

        if amap.centered():
            # Measured against the player's own neutral pose. Until that has been
            # captured this reports zero, so a biased signal cannot spin a camera while
            # the estimator is still warming up.
            raw = self.centering.feed(amap.target, raw, self._t)

        target = self._target_for(amap, raw)
        self.last_input[amap.target] = raw

        response_ms = amap.response_ms * (self.smoothing if amap.response_ms else 0.0)
        if response_ms > 0:
            alpha = 1.0 - pow(2.718281828, -self.dt / (response_ms / 1000.0))
            prev = self._axis_state.get(amap.target, target)
            target = prev + (target - prev) * alpha
        self._axis_state[amap.target] = target
        self.last_output[amap.target] = target
        out[amap.target] = target

    def _apply_button(self, bmap: ButtonMap, value: float) -> None:
        threshold = bmap.threshold if bmap.threshold is not None else 0.0
        if bmap.when and bmap.threshold is None:
            expr = self._gate_cache.get(bmap.when)
            if expr is None:
                try:
                    expr = CompiledExpr(bmap.when)
                except ProfileError:
                    return
                self._gate_cache[bmap.when] = expr
            fire = expr(self._signals, self.active_modes)
        else:
            fire = value > threshold

        if bmap.latch:
            if fire:
                self._latched.add(bmap.target)
                self._hold_until[bmap.target] = self._t + self.dt * 3
            elif value <= threshold * 0.5:
                self._latched.discard(bmap.target)
            return

        # A held condition must fire exactly once. Two independent gates:
        #   * release gate — the condition has to drop before it can fire again
        #   * time gate    — the cooldown has to expire
        cooldown_ok = self._t >= self._next_ok.get(bmap.target, 0.0)

        if fire:
            if bmap.target in self._armed and cooldown_ok:
                self._armed.discard(bmap.target)
                self._hold_until[bmap.target] = self._t + bmap.hold_ms / 1000.0
                self._next_ok[bmap.target] = self._t + max(bmap.hold_ms, bmap.cooldown_ms) / 1000.0
        else:
            # Re-arm with hysteresis: the signal must drop below half the trigger point.
            # Re-arming on every non-fire frame would make a held signal retrigger at
            # every cooldown expiry, which is exactly the "unintended repeated action"
            # this whole design is meant to prevent.
            if value < threshold * 0.5:
                self._armed.add(bmap.target)

    # ---------------------------------------------------------------- public

    def tick(self, signals: dict[str, float], dt: float | None = None) -> VirtualPad:
        self._signals = signals
        if dt and dt > 0:
            self.dt = min(dt, 0.1)
        self._t += self.dt

        # Mode transitions, highest priority first so a weapon mode beats a stance.
        for m in sorted(self.profile.modes, key=lambda x: x.priority, reverse=True):
            inside = m.name in self.active_modes
            if inside:
                cond = m._exit if m.exit else m._enter
                if cond is not None and cond(signals, self.active_modes):
                    if m.exit:
                        self.active_modes.discard(m.name)
                elif m.exit:
                    pass
            else:
                if m._enter is not None and m._enter(signals, self.active_modes):
                    self.active_modes.add(m.name)

        axes: dict[str, float] = {}
        for amap in self.profile.axes:
            self._apply_axis(amap, axes)
        for m in self.profile.modes:
            if m.name in self.active_modes:
                for amap in m.axes:
                    self._apply_axis(amap, axes)

        for b in self.profile.buttons:
            self._apply_button(b, signals.get(b.source, 0.0))
        for m in self.profile.modes:
            if m.name in self.active_modes:
                for b in m.buttons:
                    self._apply_button(b, signals.get(b.source, 0.0))

        buttons = {b for b, until in self._hold_until.items() if until > self._t}
        # A trigger driven as a button must still arrive as an analog value, because
        # ViGEm has no "trigger button" — only a 0..255 axis.
        if "pad.lt" in buttons:
            axes["pad.lt"] = 1.0
        if "pad.rt" in buttons:
            axes["pad.rt"] = 1.0

        return VirtualPad(
            left_x=axes.get("pad.left_x", 0.0),
            left_y=axes.get("pad.left_y", 0.0),
            right_x=axes.get("pad.right_x", 0.0),
            right_y=axes.get("pad.right_y", 0.0),
            lt=axes.get("pad.lt", 0.0),
            rt=axes.get("pad.rt", 0.0),
            buttons={b for b in buttons if b not in TRIGGER_TARGETS},
        )

    def release_all(self) -> None:
        self._hold_until.clear()
        self._next_ok.clear()
        self._axis_state.clear()
        self._latched.clear()
        self.active_modes.clear()
